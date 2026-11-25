"""Minimal filesystem/network boundary adapted from the working native pilot."""
from pathlib import Path
import json,os,re,sys,socket,socketserver,select,threading,subprocess,time

def mount(source,target,readonly=True):
 source=Path(source).resolve();target=Path(target)
 if source.is_dir():target.mkdir(parents=True,exist_ok=True)
 else:
  target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():target.touch()
 subprocess.run(['mount','--rbind' if source.is_dir() else '--bind',str(source),str(target)],check=True)
 if readonly:subprocess.run(['mount','-o','remount,bind,ro',str(target)],check=True)
class Bridge(socketserver.ThreadingTCPServer):
 allow_reuse_address=True
 daemon_threads=True
class Forward(socketserver.BaseRequestHandler):
 def handle(self):
  with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as remote:
   try:
    remote.connect(self.server.socket_path)
    while True:
     ready,_,_=select.select([self.request,remote],[],[],30)
     for source in ready:
      data=source.recv(65536)
      if not data:return
      (remote if source is self.request else self.request).sendall(data)
   except OSError:return

def bind_cpus(job):
 if job.get('cpu_slot') is None:return
 available=sorted(os.sched_getaffinity(0));count=job['threads'];start=job['cpu_slot']*count
 chosen=available[start:start+count]
 if len(chosen)!=count:raise RuntimeError('Not enough allowed CPUs for registered research slot')
 os.sched_setaffinity(0,set(chosen))

def temporary_environment(workspace):
 # Keep compiler/model caches in the writable workspace instead of the 256MB
 # tmpfs rootfs, while keeping AF_UNIX IPC sockets short under private /tmp.
 workspace=str(workspace)
 return {'UV_CACHE_DIR':workspace+'/artifacts/uv-cache','TMPDIR':workspace+'/artifacts/tmp',
         'VLLM_CACHE_ROOT':workspace+'/artifacts/vllm-cache',
         'TORCHINDUCTOR_CACHE_DIR':workspace+'/artifacts/torchinductor-cache',
         'TRITON_CACHE_DIR':workspace+'/artifacts/triton-cache',
         'FLASHINFER_WORKSPACE_BASE':workspace+'/artifacts/flashinfer',
         'VLLM_RPC_BASE_PATH':'/tmp'}

def gpu_device_names(gpu_spec,dev_root=Path('/dev')):
 if not gpu_spec:return []
 allowed={part.strip() for part in str(gpu_spec).split(',') if part.strip().isdigit()}
 names=[]
 for p in sorted(Path(dev_root).glob('nvidia*'),key=lambda item:item.name):
  if not (p.is_file() or not p.is_dir()):continue
  if re.fullmatch(r'nvidia\d+',p.name) and p.name[6:] not in allowed:continue
  names.append(p.name)
 return names

def visible_cuda_devices(gpu_spec,mounted_devices):
 if not gpu_spec:return ''
 cards=[n for n in mounted_devices if re.fullmatch(r'nvidia\d+',n)]
 return ','.join(str(i) for i in range(len(cards)))

def python_backing_prefixes(python_bin,root,workspace):
 if not python_bin:return []
 def dest(p):return Path(root)/str(p).lstrip('/')
 prefixes=[];ws=Path(workspace)
 for name in ('python3','python'):
  cur=Path(python_bin)/name
  for _ in range(4):
   in_root=dest(cur)
   if in_root.is_symlink():
    link=in_root.readlink()
    cur=link if link.is_absolute() else Path(os.path.normpath(cur.parent/link))
    continue
   if not in_root.exists():
    prefix=cur.parent.parent if cur.parent.name=='bin' else cur.parent
    if (str(prefix) not in ('/','/usr','/bin','/sbin','/lib','/lib64','/etc','/tmp','/proc','/dev')
            and not prefix.is_relative_to(ws) and prefix not in prefixes):
     prefixes.append(prefix)
   break
 return prefixes

def main():
 j=json.loads(Path(sys.argv[1]).read_text());root=Path(j['rootfs'])
 bind_cpus(j)
 subprocess.run(['mount','--make-rprivate','/'],check=True)
 subprocess.run(['mount','-t','tmpfs','-o','size=256M','tmpfs',str(root)],check=True)
 def dest(p):return root/str(p).lstrip('/')
 for p in ['/usr','/bin','/sbin','/lib','/lib64','/etc',*(['/sys'] if j.get('gpu') else [])]:
  if Path(p).exists():mount(p,dest(p))
 for p in ['proc','dev','tmp','home/rsi']:dest('/'+p).mkdir(parents=True,exist_ok=True)
 subprocess.run(['mount','-t','proc','proc',str(root/'proc')],check=True)
 subprocess.run(['mount','-t','tmpfs','-o','size=1G','tmpfs',str(root/'tmp')],check=True)
 (root/'dev/shm').mkdir()
 subprocess.run(['mount','-t','tmpfs','-o','size=8G,mode=1777','tmpfs',str(root/'dev/shm')],check=True)
 gpu_devices=gpu_device_names(j.get('gpu'))
 devices=['null','zero','random','urandom','tty']+gpu_devices
 for n in devices:
  if Path('/dev',n).exists():mount(Path('/dev',n),root/'dev'/n,False)
 for p in j['writable']:
  if isinstance(p,dict):mount(p['source'],dest(p['target']),False)
  else:mount(p,dest(p),False)
 for p in j['readonly']:
  if isinstance(p,dict):mount(p['source'],dest(p['target']))
  else:mount(p,dest(p))
 for prefix in python_backing_prefixes(j.get('python_bin'),root,j['workspace']):
  try:
   if prefix.exists():mount(prefix,dest(prefix))
  except (PermissionError,subprocess.CalledProcessError):
   pass
 if j.get('socket'):mount(j['socket'],dest('/opt/rsi/proxy.sock'))
 mount('/bin/bash',dest('/opt/rsi/real-bash'))
 mount(j['bash'],dest('/usr/bin/bash'))
 mount(j['bash'],dest('/bin/bash'))
 subprocess.run(['ip','link','set','lo','up'],check=True)
 os.chroot(root);os.chdir(j['workspace'])
 if j.get('socket'):
  server=Bridge(('127.0.0.1',18081),Forward);server.socket_path='/opt/rsi/proxy.sock'
  threading.Thread(target=server.serve_forever,daemon=True).start()
 env={'HOME':'/home/rsi','USER':'rsi','LANG':'C.UTF-8','TZ':'Asia/Shanghai','TERM':'dumb',
      'CODEX_HOME':j['config'],'PATH':j['python_bin']+':/opt/rsi:/usr/local/bin:/usr/bin:/bin','SHELL':'/bin/bash',
      'CUDA_VISIBLE_DEVICES':visible_cuda_devices(j.get('gpu'),gpu_devices),'OMP_NUM_THREADS':str(j.get('threads',2)),'OPENBLAS_NUM_THREADS':str(j.get('threads',2)),'MKL_NUM_THREADS':str(j.get('threads',2)),
      'PYTHONHASHSEED':str(j.get('seed',20261015)),'RSI_SEED':str(j.get('seed',20261015)),
      'HTTP_PROXY':'http://127.0.0.1:18081','HTTPS_PROXY':'http://127.0.0.1:18081',
      'http_proxy':'http://127.0.0.1:18081','https_proxy':'http://127.0.0.1:18081',
      'NO_PROXY':'localhost,127.0.0.1,::1','no_proxy':'localhost,127.0.0.1,::1'}
 if j.get('numpy_disabled_features'):env['NPY_DISABLE_CPU_FEATURES']=j['numpy_disabled_features']
 env['NUMBA_NUM_THREADS']=str(j['threads'])
 if j.get('deadline_epoch') is not None:env['RSI_NATIVE_DEADLINE_EPOCH']=str(j['deadline_epoch'])
 if j.get('mcp_tool_timeout_ms') is not None:env['MCP_TOOL_TIMEOUT']=str(j['mcp_tool_timeout_ms'])
 if j.get('codex_agent') and not j.get('codex_chatgpt_auth'):env['RSI_CODEX_GATEWAY_KEY']='task-local-gateway'
 if j.get('thin_loop_agent'):
  env['RSI_THIN_LOOP_GATEWAY_KEY']='task-local-gateway'
  env['RSI_MODEL_BASE_URL']=j['model_base_url']
 if j.get('extra_env'):env.update({str(k):str(v) for k,v in j['extra_env'].items()})
 if j.get('ds41_agent'):
  provider_key=os.environ.get('RSI_DS41_PROVIDER_KEY','')
  if not provider_key:raise RuntimeError('Host did not provide DS4.1 credential')
  model=j['model']
  env.update(ANTHROPIC_BASE_URL=j['model_base_url'],ANTHROPIC_AUTH_TOKEN=provider_key,
   ANTHROPIC_MODEL=model,ANTHROPIC_SMALL_FAST_MODEL=model,
   ANTHROPIC_DEFAULT_HAIKU_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,ANTHROPIC_DEFAULT_OPUS_MODEL=model,
   CLAUDE_CONFIG_DIR=j['workspace']+'/.agent-home',CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',
   CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS='1',CLAUDE_CODE_EFFORT_LEVEL='high',DISABLE_AUTOUPDATER='1',
   CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(j.get('model_max_output_tokens',16384)),BASH_MAX_TIMEOUT_MS='600000',
   CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS='0')
  for alias in ['HAIKU','SONNET','OPUS']:
   env['ANTHROPIC_DEFAULT_'+alias+'_MODEL_SUPPORTED_CAPABILITIES']='effort,thinking,interleaved_thinking'
  env.update(ANTHROPIC_CUSTOM_MODEL_OPTION=model,ANTHROPIC_CUSTOM_MODEL_OPTION_SUPPORTED_CAPABILITIES='effort,thinking,interleaved_thinking')
 caches=temporary_environment(j['workspace']);env.update(caches)
 for key in ['UV_CACHE_DIR','TMPDIR','VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','FLASHINFER_WORKSPACE_BASE']:
  Path(env[key]).mkdir(parents=True,exist_ok=True)
 if j.get('tool_memory_gib'):
  import resource
  size=j['tool_memory_gib']*1024**3;resource.setrlimit(resource.RLIMIT_DATA,(size,size))
 completed=subprocess.run(j['command'],input=j.get('prompt',''),text=True,env=env)
 if j.get('exit_receipt_fd') is not None:
  os.write(j['exit_receipt_fd'],json.dumps({'exit_code':completed.returncode,'ended_epoch':time.time()}).encode())
  os.close(j['exit_receipt_fd'])
 raise SystemExit(completed.returncode)
if __name__=='__main__':main()
