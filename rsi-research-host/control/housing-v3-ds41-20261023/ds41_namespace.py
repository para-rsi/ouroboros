"""Minimal filesystem/network boundary adapted from the working native pilot."""
from pathlib import Path
import ctypes,json,os,re,sys,socket,socketserver,select,threading,subprocess,time

_OCTAL_RE=re.compile(r'\\([0-7]{3})')
_PRESERVED_VFS_FLAGS=('nosuid','nodev','noexec','noatime','nodiratime','relatime','strictatime','nosymfollow')
_SYSFS_PSEUDO_FSTYPES=frozenset({'tracefs','debugfs','securityfs','pstore','bpf','configfs','efivarfs','fusectl'})
_SYSTEM_PREFIXES=frozenset({'/','/usr','/bin','/sbin','/lib','/lib64','/etc','/tmp','/proc','/dev'})

def _drop_capabilities():
 """Drop all Linux capabilities (ambient, bounding, effective/permitted/inheritable) and set PR_SET_NO_NEW_PRIVS."""
 libc=ctypes.CDLL(None,use_errno=True)
 prctl=libc.prctl
 prctl.argtypes=[ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong]
 prctl.restype=ctypes.c_int
 PR_CAPBSET_DROP=24
 PR_SET_NO_NEW_PRIVS=38
 PR_CAP_AMBIENT=47
 PR_CAP_AMBIENT_CLEAR_ALL=4
 if prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)!=0:
  err=ctypes.get_errno()
  raise OSError(err,f'prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}')
 if prctl(PR_CAP_AMBIENT,PR_CAP_AMBIENT_CLEAR_ALL,0,0,0)!=0:
  err=ctypes.get_errno()
  if err!=22:
   raise OSError(err,f'prctl(PR_CAP_AMBIENT_CLEAR_ALL) failed: {os.strerror(err)}')
 try:
  last_cap=int(Path('/proc/sys/kernel/cap_last_cap').read_text().strip())
 except (OSError,ValueError):
  last_cap=63
 for cap in range(last_cap+1):
  if prctl(PR_CAPBSET_DROP,cap,0,0,0)!=0:
   err=ctypes.get_errno()
   if err==22:break
   raise OSError(err,f'prctl(PR_CAPBSET_DROP,{cap}) failed: {os.strerror(err)}')
 class _CapHeader(ctypes.Structure):
  _fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int32)]
 class _CapData(ctypes.Structure):
  _fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
 hdr=_CapHeader(0x20080522,0)
 data=(_CapData*2)()
 capset=libc.capset
 capset.argtypes=[ctypes.POINTER(_CapHeader),ctypes.POINTER(_CapData)]
 capset.restype=ctypes.c_int
 if capset(ctypes.byref(hdr),data)!=0:
  err=ctypes.get_errno()
  raise OSError(err,f'capset failed: {os.strerror(err)}')
 status_text=Path('/proc/self/status').read_text(encoding='utf-8',errors='replace')
 for field in ('CapEff:','CapPrm:','CapInh:'):
  for line in status_text.splitlines():
   if line.startswith(field):
    val=line.split(':',1)[1].strip()
    if int(val,16)!=0:
     raise RuntimeError(f'Capability drop verification failed: {field} {val}')
    break

def _norm_abs(path):
 return os.path.normpath('/'+str(path).lstrip('/'))

def unescape_mountinfo(raw):
 return _OCTAL_RE.sub(lambda m:chr(int(m.group(1),8)),raw)

def parse_mountinfo(text):
 entries=[]
 for line in text.splitlines():
  line=line.strip()
  if not line:continue
  left,sep,right=line.partition(' - ')
  if not sep:continue
  lp=left.split(' ');rp=right.split(' ')
  if len(lp)<6 or len(rp)<2:continue
  mp=_norm_abs(unescape_mountinfo(lp[4]))
  opts=tuple(o for o in lp[5].split(',') if o)
  entries.append({'mount_point':mp,'mount_options':opts,'fs_type':unescape_mountinfo(rp[0]),'mount_source':unescape_mountinfo(rp[1]),'root':unescape_mountinfo(lp[3])})
 return entries

def read_mountinfo(path='/proc/self/mountinfo'):
 entries=parse_mountinfo(Path(path).read_text(encoding='utf-8',errors='replace'))
 if not entries:raise RuntimeError(f'Empty or unreadable mountinfo: {path}')
 return entries

def _is_same_or_under(path,prefix):
 return path.startswith('/') if prefix=='/' else (path==prefix or path.startswith(prefix+'/'))

def find_mount_entry(path,entries):
 norm=_norm_abs(path);best=None;best_len=-1
 for e in entries:
  mp=e['mount_point']
  if _is_same_or_under(norm,mp):
   ml=0 if mp=='/' else len(mp)
   if ml>=best_len:best=e;best_len=ml
 return best

def descendant_mount_entries(prefix,entries,*,include_self=True):
 norm=_norm_abs(prefix);latest={}
 for e in entries:
  mp=e['mount_point']
  if mp==norm and include_self:latest[mp]=e
  elif norm=='/' and mp!='/':latest[mp]=e
  elif norm!='/' and mp.startswith(norm+'/'):latest[mp]=e
 return list(latest.values())

def remount_ro_options(mount_options):
 opts=set(mount_options)
 keep=[f for f in _PRESERVED_VFS_FLAGS if f in opts]
 return ','.join(['remount','bind','ro',*keep])

def _is_unreachable_sysfs_submount(root_norm,entry,*,stat_fn=os.stat):
 if root_norm!='/sys' or entry['fs_type'] not in _SYSFS_PSEUDO_FSTYPES:return False
 try:
  stat_fn(entry['mount_point']);return False
 except PermissionError:
  return True
 except OSError:
  return False

def mount(source,target,readonly=True,*,mountinfo_path='/proc/self/mountinfo',run_fn=subprocess.run,stat_fn=os.stat):
 source=Path(source).resolve();target=Path(target)
 source_norm=_norm_abs(source);target_norm=_norm_abs(target)
 if source.is_dir():
  target.mkdir(parents=True,exist_ok=True)
  pre_entries=read_mountinfo(mountinfo_path)
  has_submounts=bool(descendant_mount_entries(source_norm,pre_entries,include_self=False))
  bind_flag='--rbind' if has_submounts else '--bind'
 else:
  target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():target.touch()
  bind_flag='--bind'
 run_fn(['mount',bind_flag,str(source),str(target)],check=True)
 if readonly:
  post_entries=read_mountinfo(mountinfo_path)
  targets=descendant_mount_entries(target_norm,post_entries,include_self=True)
  if not any(e['mount_point']==target_norm for e in targets):
   raise RuntimeError(f'Readonly bind mount missing from mountinfo: {target_norm}')
  remounted=[]
  for e in sorted(targets,key=lambda item:len(item['mount_point']),reverse=True):
   mp=e['mount_point']
   if mp!=target_norm and _is_unreachable_sysfs_submount(source_norm,e,stat_fn=stat_fn):
    continue
   opt_str=remount_ro_options(e['mount_options'])
   proc=run_fn(['mount','-o',opt_str,mp],capture_output=True,text=True)
   if getattr(proc,'returncode',0)!=0:
    detail=(getattr(proc,'stderr','') or getattr(proc,'stdout','') or f'rc={proc.returncode}').strip()
    raise RuntimeError(f'Failed to remount readonly mount {mp} (fstype={e["fs_type"]}, opts={opt_str}): {detail}')
   remounted.append(mp)
  verify_entries=read_mountinfo(mountinfo_path)
  for mp in remounted:
   cur=find_mount_entry(mp,verify_entries)
   if cur is None or 'ro' not in cur['mount_options']:
    raise RuntimeError(f'Mount did not transition to ro after remount: {mp} ({cur})')

def verify_sandbox_mounts(readonly_targets,writable_targets,*,mountinfo_path='/proc/self/mountinfo',statvfs_fn=os.statvfs,stat_fn=os.stat):
 entries=read_mountinfo(mountinfo_path)
 writable_norms=list(dict.fromkeys(_norm_abs(p) for p in writable_targets if p))
 readonly_norms=list(dict.fromkeys(_norm_abs(p) for p in readonly_targets if p))
 for wp in writable_norms:
  try:flags=statvfs_fn(wp).f_flag
  except OSError as exc:raise RuntimeError(f'Writable sandbox path inaccessible: {wp}: {exc}') from exc
  if flags&os.ST_RDONLY:
   raise RuntimeError(f'Declared writable sandbox path is read-only (ST_RDONLY): {wp}')
  entry=find_mount_entry(wp,entries)
  if entry is None or 'rw' not in entry['mount_options'] or 'ro' in entry['mount_options']:
   raise RuntimeError(f'Declared writable sandbox path is not rw in mountinfo: {wp} ({entry})')
 for rp in readonly_norms:
  try:flags=statvfs_fn(rp).f_flag
  except OSError as exc:raise RuntimeError(f'Readonly sandbox path inaccessible: {rp}: {exc}') from exc
  if not (flags&os.ST_RDONLY):
   raise RuntimeError(f'Declared readonly sandbox path is NOT read-only (missing ST_RDONLY): {rp}')
  entry=find_mount_entry(rp,entries)
  if entry is None or 'ro' not in entry['mount_options']:
   raise RuntimeError(f'Declared readonly sandbox path is NOT ro in mountinfo: {rp} ({entry})')
  for sub in descendant_mount_entries(rp,entries,include_self=False):
   smp=sub['mount_point']
   if any(_is_same_or_under(smp,wp) for wp in writable_norms):continue
   if _is_unreachable_sysfs_submount(rp,sub,stat_fn=stat_fn):continue
   if 'ro' not in sub['mount_options']:
    raise RuntimeError(f'Readonly sandbox target {rp} contains writable descendant mount {smp} ({sub["mount_options"]})')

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

def _wrapper_python_targets(file_path):
 targets=[]
 try:
  if not file_path.is_file() or file_path.stat().st_size>8192:return targets
  raw=file_path.read_bytes()
  if not raw.startswith(b'#!'):return targets
  text=raw.decode('utf-8',errors='ignore')
 except OSError:
  return targets
 rt_val=None
 for line in text.splitlines():
  m=re.match(r'^\s*_RT=["\']?(/[^"\'\s]+)["\']?\s*$',line)
  if m:rt_val=m.group(1)
  m_exec=re.search(r'\bexec\s+["\']?([^"\'\s]+)["\']?',line)
  if m_exec:
   cand=m_exec.group(1)
   if rt_val:cand=cand.replace('${_RT}',rt_val).replace('$_RT',rt_val)
   if cand.startswith('/') and '$' not in cand:targets.append(Path(os.path.normpath(cand)))
 if rt_val and not targets:
  targets.append(Path(os.path.normpath(rt_val))/'bin'/'python')
 return targets

def python_backing_prefixes(python_bin,root,workspace):
 if not python_bin:return []
 def dest(p):return Path(root)/str(p).lstrip('/')
 prefixes=[];ws=Path(workspace);visited=set()
 def _record(prefix):
  norm=Path(_norm_abs(prefix))
  if str(norm) not in _SYSTEM_PREFIXES and not norm.is_relative_to(ws) and norm not in prefixes:
   prefixes.append(norm)
 queue=[(Path(python_bin)/name,True) for name in ('python3','python')]
 while queue:
  cur,is_entry=queue.pop(0)
  for hop in range(8):
   key=str(cur)
   if key in visited:break
   visited.add(key)
   in_root=dest(cur)
   if in_root.is_symlink():
    link=in_root.readlink()
    cur=link if link.is_absolute() else Path(os.path.normpath(cur.parent/link))
    is_entry=False
    continue
   if in_root.exists():
    for target in _wrapper_python_targets(in_root):
     if str(target) not in visited:queue.append((target,False))
    cfg=in_root.parent.parent/'pyvenv.cfg' if in_root.parent.name=='bin' else None
    if cfg is not None and cfg.is_file():
     for line in cfg.read_text(encoding='utf-8',errors='ignore').splitlines():
      if line.strip().startswith('home') and '=' in line:
       home_p=Path(line.split('=',1)[1].strip())
       if home_p.is_absolute() and not dest(home_p).exists():
        _record(home_p.parent if home_p.name=='bin' else home_p)
    break
   if is_entry and hop==0:
    break
   prefix=cur.parent.parent if cur.parent.name=='bin' else cur.parent
   _record(prefix)
   host_p=Path(cur)
   if host_p.is_symlink():
    link=host_p.readlink()
    cur=link if link.is_absolute() else Path(os.path.normpath(cur.parent/link))
    is_entry=False
    continue
   if host_p.is_file():
    for target in _wrapper_python_targets(host_p):
     if str(target) not in visited:queue.append((target,False))
    cfg=host_p.parent.parent/'pyvenv.cfg' if host_p.parent.name=='bin' else None
    if cfg is not None and cfg.is_file():
     for line in cfg.read_text(encoding='utf-8',errors='ignore').splitlines():
      if line.strip().startswith('home') and '=' in line:
       home_p=Path(line.split('=',1)[1].strip())
       if home_p.is_absolute() and not dest(home_p).exists():
        _record(home_p.parent if home_p.name=='bin' else home_p)
   break
 return prefixes

def setup_dev_symlinks(root):
 dev=Path(root)/'dev'
 dev.mkdir(parents=True,exist_ok=True)
 for name,target in (('fd','/proc/self/fd'),('stdin','/proc/self/fd/0'),('stdout','/proc/self/fd/1'),('stderr','/proc/self/fd/2')):
  link=dev/name
  if not link.exists() and not link.is_symlink():
   link.symlink_to(target)

def main():
 j=json.loads(Path(sys.argv[1]).read_text());root=Path(j['rootfs'])
 bind_cpus(j)
 subprocess.run(['mount','--make-rprivate','/'],check=True)
 subprocess.run(['mount','-t','tmpfs','-o','size=256M','tmpfs',str(root)],check=True)
 def dest(p):return root/str(p).lstrip('/')
 ro_verify=[];rw_verify=[]
 for p in ['/usr','/bin','/sbin','/lib','/lib64','/etc',*(['/sys'] if j.get('gpu') else [])]:
  if Path(p).exists():
   mount(p,dest(p))
   ro_verify.append(p)
 for p in ['proc','dev','tmp','home/rsi']:dest('/'+p).mkdir(parents=True,exist_ok=True)
 subprocess.run(['mount','-t','proc','proc',str(root/'proc')],check=True)
 subprocess.run(['mount','-t','tmpfs','-o','size=1G','tmpfs',str(root/'tmp')],check=True)
 (root/'dev/shm').mkdir()
 subprocess.run(['mount','-t','tmpfs','-o','size=8G,mode=1777','tmpfs',str(root/'dev/shm')],check=True)
 gpu_devices=gpu_device_names(j.get('gpu'))
 devices=['null','zero','random','urandom','tty']+gpu_devices
 for n in devices:
  if Path('/dev',n).exists():mount(Path('/dev',n),root/'dev'/n,False)
 setup_dev_symlinks(root)
 for p in j['writable']:
  if isinstance(p,dict):
   mount(p['source'],dest(p['target']),False)
   rw_verify.append(p['target'])
  else:
   mount(p,dest(p),False)
   rw_verify.append(p)
 for p in j['readonly']:
  if isinstance(p,dict):
   mount(p['source'],dest(p['target']))
   ro_verify.append(p['target'])
  else:
   mount(p,dest(p))
   ro_verify.append(p)
 for prefix in python_backing_prefixes(j.get('python_bin'),root,j['workspace']):
  if prefix.exists():
   mount(prefix,dest(prefix))
   ro_verify.append(str(prefix))
 if j.get('socket'):mount(j['socket'],dest('/opt/rsi/proxy.sock'))
 mount('/bin/bash',dest('/opt/rsi/real-bash'))
 mount(j['bash'],dest('/usr/bin/bash'))
 mount(j['bash'],dest('/bin/bash'))
 subprocess.run(['ip','link','set','lo','up'],check=True)
 os.chroot(root);os.chdir(j['workspace'])
 verify_sandbox_mounts(ro_verify,rw_verify)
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
 _drop_capabilities()
 completed=subprocess.run(j['command'],input=j.get('prompt',''),text=True,env=env)
 if j.get('exit_receipt_fd') is not None:
  os.write(j['exit_receipt_fd'],json.dumps({'exit_code':completed.returncode,'ended_epoch':time.time()}).encode())
  os.close(j['exit_receipt_fd'])
 raise SystemExit(completed.returncode)
if __name__=='__main__':main()
