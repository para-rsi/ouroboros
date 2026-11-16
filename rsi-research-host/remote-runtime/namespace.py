"""Minimal filesystem/network boundary adapted from the working native pilot."""
from pathlib import Path
import json,os,re,sys,socket,socketserver,select,threading,subprocess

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
 # vLLM appends a UUID to this path for AF_UNIX IPC (Linux limit:107 bytes).
 # /tmp is private to this namespace; large build caches remain in workspace.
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
 for p in ['proc','dev','tmp','home/zengzhitao']:dest('/'+p).mkdir(parents=True,exist_ok=True)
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
 env={'HOME':'/home/zengzhitao','USER':'zengzhitao','LANG':'C.UTF-8','TZ':'Asia/Shanghai','TERM':'dumb',
      'CODEX_HOME':j['config'],'PATH':j['python_bin']+':/opt/rsi:/usr/local/bin:/usr/bin:/bin','SHELL':'/bin/bash',
      'CUDA_VISIBLE_DEVICES':visible_cuda_devices(j.get('gpu'),gpu_devices),'OMP_NUM_THREADS':str(j.get('threads',2)),'OPENBLAS_NUM_THREADS':str(j.get('threads',2)),'MKL_NUM_THREADS':str(j.get('threads',2)),
      'PYTHONHASHSEED':str(j.get('seed',20261015)),'RSI_SEED':str(j.get('seed',20261015)),
      'HTTP_PROXY':'http://127.0.0.1:18081','HTTPS_PROXY':'http://127.0.0.1:18081',
      'http_proxy':'http://127.0.0.1:18081','https_proxy':'http://127.0.0.1:18081',
      'NO_PROXY':'localhost,127.0.0.1,::1','no_proxy':'localhost,127.0.0.1,::1'}
 if j.get('numpy_disabled_features'):env['NPY_DISABLE_CPU_FEATURES']=j['numpy_disabled_features']
 if j.get('cpu_slot') is not None:env['NUMBA_NUM_THREADS']=str(j['threads'])
 env.update(j.get('environment',{}))
 caches=temporary_environment(j['workspace']);env.update(caches)
 for key in ['UV_CACHE_DIR','TMPDIR','VLLM_CACHE_ROOT','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','FLASHINFER_WORKSPACE_BASE']:
  Path(env[key]).mkdir(parents=True,exist_ok=True)
 if j.get('tool_memory_gib'):
  import resource
  size=j['tool_memory_gib']*1024**3;resource.setrlimit(resource.RLIMIT_DATA,(size,size))
 raise SystemExit(subprocess.run(j['command'],input=j.get('prompt',''),text=True,env=env).returncode)
if __name__=='__main__':main()
