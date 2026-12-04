"""Copied to the pilot's own GPU52 directory; controls only that pilot's units."""
from pathlib import Path
import fcntl,json,os,re,signal,socket,stat,subprocess,sys,time

os.environ.setdefault('XDG_RUNTIME_DIR','/run/user/'+str(os.getuid()))
os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS','unix:path='+os.environ['XDG_RUNTIME_DIR']+'/bus')
BASE=Path(__file__).resolve().parent
MEMORY_GIB=int(os.environ.get("RSI_GPU_WORKER_MEMORY_GIB", "200"))
CPU_THREADS=int(os.environ.get("RSI_GPU_WORKER_THREADS", "16"))
SHELL_MEMORY_GIB=int(os.environ.get("RSI_GPU_SHELL_MEMORY_GIB", "60"))
DEFAULT_LOCAL_ROOT='/mnt/zt/local'
DEFAULT_DISK4_ROOT='/mnt/zt/disk4'
DEFAULT_NFS_SERVER='172.28.4.16'
_OCTAL_RE=re.compile(r'\\([0-7]{3})')
_NFS_FSTYPES=frozenset({'nfs','nfs4'})
_LOCAL_FSTYPES=frozenset({'ext4','xfs','btrfs','zfs'})
_GPU16_BIND_FSTYPES=frozenset({'ext4','xfs'})

def _norm_abs(path):
 raw=str(path)
 if not raw or not raw.startswith('/') or '\x00' in raw:
  raise ValueError(f'Expected absolute path: {path!r}')
 return os.path.normpath('/'+raw.lstrip('/'))

def _norm_nfs_source(source):
 raw=str(source or '').strip()
 if ':' not in raw:return raw.rstrip('/') or '/'
 host,exp=raw.split(':',1)
 if exp.startswith('/'):exp=os.path.normpath('/'+exp.lstrip('/'))
 return f'{host.strip()}:{exp}'

def _detect_host_label(deployment_cfg=None):
 cfg=deployment_cfg if isinstance(deployment_cfg,dict) else {}
 raw=str(cfg.get('host_label') or cfg.get('local_host') or os.environ.get('RSI_HOST_LABEL') or '').strip().lower()
 if raw:
  tail=raw.rsplit('@',1)[-1]
  return {'172.28.4.16':'gpu16','gpu16':'gpu16','172.28.4.52':'gpu52','gpu52':'gpu52','172.28.4.3':'gpu03','gpu03':'gpu03','gpu3':'gpu03','172.28.4.81':'gpu81','gpu81':'gpu81'}.get(tail,raw)
 try:hn=socket.gethostname().strip().lower()
 except OSError:return ''
 for pat,lbl in ((r'(?:^|-)gpu-?0*16(?:$|-|\.)','gpu16'),(r'(?:^|-)gpu-?0*52(?:$|-|\.)','gpu52'),(r'(?:^|-)gpu-?0*3(?:$|-|\.)','gpu03'),(r'(?:^|-)gpu-?0*81(?:$|-|\.)','gpu81')):
  if re.search(pat,hn):return lbl
 return ''

def _unescape_mountinfo(raw):
 return _OCTAL_RE.sub(lambda m:chr(int(m.group(1),8)),raw)

def _parse_mountinfo(text):
 entries=[]
 for line in text.splitlines():
  line=line.strip()
  if not line:continue
  left,sep,right=line.partition(' - ')
  if not sep:continue
  lp=left.split(' ');rp=right.split(' ')
  if len(lp)<6 or len(rp)<2:continue
  entries.append({
   'mount_point':_norm_abs(_unescape_mountinfo(lp[4])),
   'mount_options':tuple(o for o in lp[5].split(',') if o),
   'fs_type':_unescape_mountinfo(rp[0]),
   'mount_source':_unescape_mountinfo(rp[1]),
   'root':_unescape_mountinfo(lp[3]),
  })
 return entries

def _find_mount(path,entries):
 norm=_norm_abs(path);best=None;best_len=-1
 for e in entries:
  mp=e['mount_point']
  if mp=='/' or norm==mp or norm.startswith(mp+'/'):
   ml=0 if mp=='/' else len(mp)
   if ml>=best_len:best=e;best_len=ml
 return best

def _local_root():
 return _norm_abs(os.environ.get('RSI_LOCAL_ROOT') or DEFAULT_LOCAL_ROOT)

def _disk4_root():
 return _norm_abs(os.environ.get('RSI_DISK4_ROOT') or DEFAULT_DISK4_ROOT)

def validate_mount_anchor(path,*,expect_kind,mountinfo_path=None,check_access=True,expected_mountpoint=None,expected_source=None,expected_root=None,allow_whole_disk_gpu52_compat=False):
 """Fail-closed /proc/self/mountinfo check BEFORE any stat/ls/mkdir on target path.
 expect_kind: 'remote_nfs' | 'remote_local' | 'gpu16_bind' | 'local_disk'
 """
 norm=_norm_abs(path)
 mi_path=mountinfo_path or os.environ.get('RSI_MOUNTINFO_PATH') or '/proc/self/mountinfo'
 entries=_parse_mountinfo(Path(mi_path).read_text(encoding='utf-8',errors='replace'))
 if not entries:raise RuntimeError(f'Empty or unreadable mountinfo: {mi_path}')
 entry=_find_mount(norm,entries)
 if entry is None:raise RuntimeError(f'No mountinfo entry for {norm}')
 if entry['fs_type']=='autofs':
  raise RuntimeError(f'Anchor {norm} resolved to autofs at {entry["mount_point"]} (fail-closed)')
 if entry['mount_point']=='/':
  raise RuntimeError(f'Anchor {norm} is not mounted (resolved to / fstype={entry["fs_type"]})')
 scope='scoped'
 if expect_kind=='remote_nfs':
  if entry['fs_type'] not in _NFS_FSTYPES:
   raise RuntimeError(f'Remote NFS anchor {norm} has fstype={entry["fs_type"]!r} at {entry["mount_point"]} (expected nfs/nfs4)')
  actual_src=_norm_nfs_source(entry['mount_source'])
  exp_mp=_norm_abs(expected_mountpoint) if expected_mountpoint else None
  exp_src=_norm_nfs_source(expected_source) if expected_source else None
  matched_scoped=(exp_mp is None or entry['mount_point']==exp_mp) and (exp_src is None or actual_src==exp_src)
  matched_compat=(allow_whole_disk_gpu52_compat and exp_mp=='/mnt/disk3/zengzhitao' and entry['mount_point']=='/mnt/disk3' and actual_src==f'{DEFAULT_NFS_SERVER}:/mnt/disk3')
  if matched_scoped:scope='scoped'
  elif matched_compat:scope='whole_disk_gpu52_compat'
  else:raise RuntimeError(f'Remote NFS anchor {norm} mismatch: mp={entry["mount_point"]!r} source={actual_src!r} (expected mp={exp_mp!r} source={exp_src!r})')
 elif expect_kind=='remote_local':
  if entry['fs_type'] not in _LOCAL_FSTYPES:
   raise RuntimeError(f'Local anchor {norm} has disallowed fstype={entry["fs_type"]!r} at {entry["mount_point"]} (expected {sorted(_LOCAL_FSTYPES)})')
  if expected_mountpoint and entry['mount_point']!=_norm_abs(expected_mountpoint):
   raise RuntimeError(f'Local anchor {norm} resolved to {entry["mount_point"]} instead of {expected_mountpoint}')
 elif expect_kind=='gpu16_bind':
  if entry['fs_type'] not in _GPU16_BIND_FSTYPES or (expected_mountpoint and entry['mount_point']!=_norm_abs(expected_mountpoint)):
   raise RuntimeError(f'GPU16 bind anchor {norm} invalid: fstype={entry["fs_type"]} mp={entry["mount_point"]}')
  if expected_root is not None:
   act_r=_norm_abs(entry['root']) if entry['root'].startswith('/') else entry['root']
   if act_r!=_norm_abs(expected_root):
    raise RuntimeError(f'GPU16 bind anchor {norm} wrong mountinfo root={entry["root"]!r} (expected {expected_root!r})')
 elif expect_kind=='local_disk':
  if entry['fs_type'] not in _LOCAL_FSTYPES:
   raise RuntimeError(f'Local disk anchor {norm} has unexpected fstype={entry["fs_type"]!r}')
  if expected_mountpoint and entry['mount_point']!=_norm_abs(expected_mountpoint):
   raise RuntimeError(f'Local disk anchor {norm} resolved to {entry["mount_point"]} instead of {expected_mountpoint}')
 else:
  raise ValueError(f'Unknown anchor kind: {expect_kind!r}')
 if check_access:
  try:st=os.stat(norm)
  except OSError as exc:raise RuntimeError(f'Anchor path inaccessible ({norm}): {exc}') from exc
  need=(os.R_OK|os.X_OK) if stat.S_ISDIR(st.st_mode) else os.R_OK
  if not os.access(norm,need):raise RuntimeError(f'Anchor path permission denied: {norm}')
 return {**entry,'mount_scope':scope}

def _validate_known_anchor(path,*,host_label,mountinfo_path=None,check_access=True):
 norm=_norm_abs(path)
 is_g16=host_label=='gpu16'
 lr=_local_root();d4=_disk4_root()
 if norm==lr or norm.startswith(lr+'/'):
  return validate_mount_anchor(norm,expect_kind='gpu16_bind' if is_g16 else 'remote_local',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint=lr,expected_root='/zengzhitao-local' if (is_g16 and lr==DEFAULT_LOCAL_ROOT) else None)
 if norm==d4 or norm.startswith(d4+'/'):
  if is_g16:
   return validate_mount_anchor(norm,expect_kind='gpu16_bind',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint=d4,expected_root='/zengzhitao' if d4==DEFAULT_DISK4_ROOT else None)
  return validate_mount_anchor(norm,expect_kind='remote_nfs',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint=d4,expected_source=f'{DEFAULT_NFS_SERVER}:/mnt/disk4/zengzhitao')
 if norm=='/mnt/disk3/zengzhitao' or norm.startswith('/mnt/disk3/zengzhitao/'):
  if is_g16:
   return validate_mount_anchor(norm,expect_kind='local_disk',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint='/mnt/disk3')
  return validate_mount_anchor(norm,expect_kind='remote_nfs',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint='/mnt/disk3/zengzhitao',expected_source=f'{DEFAULT_NFS_SERVER}:/mnt/disk3/zengzhitao',allow_whole_disk_gpu52_compat=(host_label=='gpu52'))
 if norm=='/mnt/disk2/zengzhitao/local-gpu03' or norm.startswith('/mnt/disk2/zengzhitao/local-gpu03/'):
  return validate_mount_anchor(norm,expect_kind='local_disk' if is_g16 else 'remote_local',mountinfo_path=mountinfo_path,check_access=check_access)
 if norm=='/mnt/disk1/zengzhitao' or norm.startswith('/mnt/disk1/zengzhitao/'):
  if is_g16:
   return validate_mount_anchor(norm,expect_kind='local_disk',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint='/mnt/disk1')
  return validate_mount_anchor(norm,expect_kind='remote_nfs',mountinfo_path=mountinfo_path,check_access=check_access)
 if norm=='/mnt/disk2/zengzhitao' or norm.startswith('/mnt/disk2/zengzhitao/'):
  if is_g16:
   return validate_mount_anchor(norm,expect_kind='local_disk',mountinfo_path=mountinfo_path,check_access=check_access,expected_mountpoint='/mnt/disk2')
  return validate_mount_anchor(norm,expect_kind='remote_nfs',mountinfo_path=mountinfo_path,check_access=check_access)
 if norm.startswith('/mnt/'):
  return validate_mount_anchor(norm,expect_kind='local_disk' if is_g16 else 'remote_local',mountinfo_path=mountinfo_path,check_access=check_access)
 return None

def _parse_deployment_disk4_allowlist(deployment_cfg,*,disk4_root=None):
 """Load host-controlled disk4 allowlist from deployment.json or RSI_DISK4_WRITABLE_ALLOWLIST.

 Accepts both relative subdirectories (e.g. 'p2-canary-20261204') and absolute paths
 strictly under disk4_root (e.g. '/mnt/zt/disk4/p2-canary-20261204'), while rejecting
 whole-disk entries, paths outside disk4_root, and any '..' traversal.
 """
 cfg=deployment_cfg if isinstance(deployment_cfg,dict) else {}
 raw_al=None
 for key in ('disk4_writable_allowlist','allowed_disk4_subdirs','allowed_archive_prefixes'):
  if key in cfg and cfg[key] is not None:
   raw_al=cfg[key];break
 if raw_al is None:
  env_al=str(os.environ.get('RSI_DISK4_WRITABLE_ALLOWLIST') or '').strip()
  if env_al:
   if env_al.startswith('['):
    raw_al=json.loads(env_al)
   else:
    raw_al=[tok.strip() for tok in re.split(r'[,:]',env_al) if tok.strip()]
 if raw_al is None:return None
 if not isinstance(raw_al,list):raise ValueError('deployment disk4_writable_allowlist must be a list')
 d4=Path(_norm_abs(disk4_root or _disk4_root()))
 allowed_rels=[]
 for item in raw_al:
  raw_s=str(item).strip()
  if not raw_s or '\x00' in raw_s:
   raise ValueError(f'Invalid disk4_writable_allowlist entry: {item!r}')
  cand=Path(raw_s)
  if '..' in cand.parts:
   raise ValueError(f'Invalid disk4_writable_allowlist entry (traversal forbidden): {item!r}')
  if cand.is_absolute():
   cand_norm=Path(_norm_abs(raw_s))
   if cand_norm==d4:
    raise ValueError(f'Whole-disk disk4_writable_allowlist entry is forbidden: {item!r}')
   if not cand_norm.is_relative_to(d4):
    raise ValueError(f'disk4_writable_allowlist entry outside {d4}: {item!r}')
   rel_a=cand_norm.relative_to(d4)
  else:
   s=raw_s.strip('/')
   if not s or s=='.':
    raise ValueError(f'Invalid disk4_writable_allowlist entry: {item!r}')
   rel_a=Path(s)
  if not rel_a.parts or rel_a.parts==('.',) or '..' in rel_a.parts or rel_a.is_absolute() or any(p in ('','.') for p in rel_a.parts):
   raise ValueError(f'Invalid disk4_writable_allowlist entry: {item!r}')
  allowed_rels.append(rel_a)
 return allowed_rels

def resolve_disk4_writable_mounts(request,contract,deployment_cfg,*,disk4_root=None,mountinfo_path='/proc/self/mountinfo'):
 """Return validated writable /mnt/zt/disk4 subdirectory paths; requires non-empty deployment allowlist."""
 raw=None
 for src_map in (request,contract):
  if not isinstance(src_map,dict):continue
  for key in ('disk4_writable_subdirs','writable_archive_paths'):
   if key in src_map and src_map[key] is not None:
    raw=src_map[key];break
  if raw is not None:break
 if not raw:return []
 if not isinstance(raw,list):raise ValueError('disk4_writable_subdirs must be a list of relative subdirectories')
 d4=Path(_norm_abs(disk4_root or _disk4_root()))
 allowed_rels=_parse_deployment_disk4_allowlist(deployment_cfg,disk4_root=str(d4))
 if not allowed_rels:
  raise ValueError('disk4_writable_subdirs requested, but deployment disk4_writable_allowlist is missing or empty (fail-closed)')
 host_label=_detect_host_label(deployment_cfg)
 if str(d4).startswith('/mnt/'):
  _validate_known_anchor(str(d4),host_label=host_label,mountinfo_path=mountinfo_path,check_access=True)
 d4_resolved=d4.resolve()
 out=[]
 for item in raw:
  if not isinstance(item,str) or not item.strip() or '\x00' in item:
   raise ValueError(f'Invalid disk4_writable_subdirs entry: {item!r}')
  raw_s=item.strip()
  cand=Path(raw_s)
  if cand.is_absolute():
   cand_norm=Path(_norm_abs(raw_s))
   if cand_norm==d4:
    raise ValueError('Whole-disk /mnt/zt/disk4 writable mount is forbidden; specify an explicit subdirectory')
   if not cand_norm.is_relative_to(d4):
    raise ValueError(f'disk4 writable path must reside inside {d4}: {raw_s}')
   rel=cand_norm.relative_to(d4)
  else:
   rel=cand
  if not rel.parts or rel.parts==('.',) or '..' in rel.parts or any(p in ('','.') for p in rel.parts):
   raise ValueError(f'Whole-disk or traversal /mnt/zt/disk4 writable path is forbidden: {raw_s!r}')
  if not any(rel==a or rel.is_relative_to(a) for a in allowed_rels):
   raise ValueError(f'disk4 writable subdir {str(rel)!r} is not in deployment disk4_writable_allowlist')
  target=d4/rel
  # Check symlink escape on any existing prefix before mkdir
  cur=d4
  for part in rel.parts:
   cur=cur/part
   if cur.is_symlink():
    raise ValueError(f'Symlink in disk4 writable path is forbidden: {cur}')
  target.mkdir(parents=True,exist_ok=True)
  resolved=target.resolve()
  if resolved==d4_resolved or not resolved.is_relative_to(d4_resolved):
   raise ValueError(f'disk4 writable path escapes {d4}: {raw_s}')
  s_tgt=str(target)
  if s_tgt not in out:out.append(s_tgt)
 return out

def save(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2))

def unit(cid,name):return 'rsi-g52-'+cid+'-'+name+'.service'
def owner_slice(owner):return 'rsi-g52-'+re.sub(r'[^a-zA-Z0-9_]+','_',str(owner))+'.slice'

def manager(command):
 deployment=BASE/'deployment.json'
 mode=json.loads(deployment.read_text()).get('systemd_manager','user') if deployment.is_file() else 'user'
 if mode=='system':
  argv=['sudo','-n',command]
  if command=='systemd-run':argv+=['--property=User='+str(os.getuid()),'--property=Group='+str(os.getgid())]
  return argv
 if mode!='user':raise ValueError('Unknown systemd manager')
 return [command,'--user']

def queue_save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)

def queue_path(j):return BASE/'jobs'/j['cid']/'queue'/(j['name']+'.json')

def queue_policy(j):
 path=BASE/'gpu-queue.json'
 if not path.exists():return None
 policy=json.loads(path.read_text())
 return policy if j['cid'] in policy['cids'] and str(j['gpu'])==str(policy['gpu']) else None

def pid_alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
 except PermissionError:return True

def live_queue_rows(policy):
 rows=[]
 for cid in policy['cids']:
  for path in (BASE/'jobs'/cid/'queue').glob('*.json'):
   row=json.loads(path.read_text())
   if row['state'] not in ['queued','running']:continue
   if not pid_alive(row['owner_pid']):
    row.update(state='released',released_epoch=time.time(),release_reason='owner_exited');queue_save(path,row);continue
   rows.append(row)
 return rows

def gpu_sample(gpu,owners):
 free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 usage={cid:0 for cid in owners}
 output=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
 for line in output.splitlines():
  pid,mem=(int(x.strip()) for x in line.split(','))
  try:group=Path('/proc/'+str(pid)+'/cgroup').read_text()
  except OSError:continue
  for cid in owners:
   if owner_slice(cid) in group or ('rsi-g52-'+cid+'.slice') in group:usage[cid]+=mem;break
 return dict(free_mib=free,own_mib=usage)

def queue_decision(job,rows,sample):
 running=[r for r in rows if r['state']=='running'];busy={r['cid'] for r in running}
 if job['cid'] in busy:return dict(admit=False,reason='own_arm_busy')
 waiting=sorted((r for r in rows if r['state']=='queued' and r['cid'] not in busy),key=lambda r:(r['queued_epoch'],r['cid'],r['name']))
 if waiting and (waiting[0]['cid'],waiting[0]['name'])!=(job['cid'],job['name']):return dict(admit=False,reason='fifo')
 caps={cid:max(r['gpu_limit_mib'] for r in running if r['cid']==cid) for cid in busy}
 reserve=sum(max(0,cap-sample['own_mib'].get(cid,0)) for cid,cap in caps.items())
 available=sample['free_mib']-reserve
 return dict(admit=available>=job['gpu_limit_mib'],reason='capacity' if available>=job['gpu_limit_mib'] else 'memory',
             uncommitted_free_mib=available,running_arms=len(busy))

def wait_for_gpu(j,stdout):
 policy=queue_policy(j)
 if policy is None:return True
 path=queue_path(j);previous=json.loads(path.read_text()) if path.exists() else {}
 row=dict(cid=j['cid'],name=j['name'],state='queued',queued_epoch=previous.get('queued_epoch',time.time()),
          owner_pid=os.getpid(),gpu=str(j['gpu']),gpu_limit_mib=j['gpu_limit_mib'],deadline_epoch=j['deadline_epoch'])
 reason=None
 while time.time()<j['deadline_epoch']-10:
  with (BASE/'gpu-queue.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX);queue_save(path,row)
   rows=live_queue_rows(policy);sample=gpu_sample(j['gpu'],{r['cid'] for r in rows if r['state']=='running'})
   decision=queue_decision(row,rows,sample)
   if decision['admit']:
    row.update(state='running',admitted_epoch=time.time(),waited_seconds=time.time()-row['queued_epoch']);queue_save(path,row)
    print('GPU_QUEUE admitted; waited_seconds='+str(round(row['waited_seconds'],3)),file=stdout,flush=True);return True
   row['wait_reason']=decision['reason'];queue_save(path,row)
  if reason!=decision['reason']:
   reason=decision['reason'];print('GPU_QUEUE queued: '+reason+'; original deadline unchanged',file=stdout,flush=True)
  time.sleep(min(5,max(0,j['deadline_epoch']-time.time()-10)))
 row.update(state='expired',released_epoch=time.time());queue_save(path,row)
 print('GPU_QUEUE expired before command launch; original deadline unchanged',file=stdout,flush=True);return False

def release_gpu(j,code):
 if queue_policy(j) is None or not queue_path(j).exists():return
 with (BASE/'gpu-queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);row=json.loads(queue_path(j).read_text())
  row.update(state='finished',released_epoch=time.time(),exit_code=code);queue_save(queue_path(j),row)

def status(cid,name):
 p=subprocess.run(manager('systemctl')+['show',unit(cid,name),'-p','ActiveState','-p','SubState','-p','ExecMainStatus','-p','ControlGroup'],capture_output=True,text=True)
 result=dict(line.split('=',1) for line in p.stdout.splitlines() if '=' in line)
 path=queue_path(dict(cid=cid,name=name))
 if path.exists():
  result['gpu_queue']=json.loads(path.read_text())
  if result.get('ActiveState') not in ['active','activating'] and result['gpu_queue']['state'] in ['queued','running']:
   result['gpu_queue']={**result['gpu_queue'],'state':'owner_exited'}
 notice=BASE/'operator-notices'/(cid+'.json')
 if notice.is_file():result['operator_notice']=json.loads(notice.read_text())
 return result

def launch(path):
 j=json.loads(Path(path).read_text());out=Path(j['stdout']);err=Path(j['stderr'])
 with out.open('w') as stdout,err.open('w') as stderr:
  if not wait_for_gpu(j,stdout):return 124
  p=None;parent=unit(j['cid'],j['name'])
  try:
   p=subprocess.Popen(['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child',str(BASE/'python/bin/python3.12'),str(BASE/'namespace.py'),path],stdout=stdout,stderr=stderr)
   while p.poll() is None:
    q=subprocess.run(['nvidia-smi','-i',j['gpu'],'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
    own={}
    for line in q.stdout.splitlines():
     pid,mem=(int(s.strip()) for s in line.split(','))
     try:owned=parent in Path(f'/proc/{pid}/cgroup').read_text()
     except OSError:owned=False
     if owned:own[pid]=mem
    with (Path(j['workspace'])/'artifacts/gpu-resources.jsonl').open('a') as log:log.write(json.dumps({'epoch':time.time(),'own_mib':sum(own.values()),'pids':list(own),'unit':unit(j['cid'],j['name'])})+'\n')
    if sum(own.values())>j['gpu_limit_mib']:
     for pid in own:
      try:os.kill(pid,signal.SIGKILL)
      except ProcessLookupError:pass
    time.sleep(3)
   return p.returncode
  finally:
   if p is not None and p.poll() is None:p.terminate()
   release_gpu(j,p.returncode if p is not None else None)

def handle(v):
 cid=v['cid']
 if not re.fullmatch('[a-z0-9-]{1,65}',cid):raise ValueError('Invalid campaign ID')
 # Validate BASE mountinfo BEFORE creating any workspace/job directories or probing disk.
 base_norm=_norm_abs(BASE)
 base_scope=None
 pre_host_label=_detect_host_label()
 if base_norm.startswith('/mnt/'):
  base_info=_validate_known_anchor(base_norm,host_label=pre_host_label,check_access=True)
  if base_info:base_scope=base_info.get('mount_scope')
 w=BASE/'workspaces'/cid;private=BASE/'jobs'/cid;w.mkdir(parents=True,exist_ok=True);private.mkdir(parents=True,exist_ok=True)
 (w/'artifacts').mkdir(exist_ok=True)
 op=v['op']
 if op=='mkdir':
  rel=Path(v['path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('Invalid relative path')
  (w/rel).mkdir(parents=True,exist_ok=True);return {'ok':True,'server_epoch':time.time()}
 if op=='stop_all':
  names=[p.stem for p in private.glob('*.json')]
  for name in names:subprocess.run(manager('systemctl')+['stop',unit(cid,name)],capture_output=True)
  return {'ok':True,'stopped':names,'states':{n:status(cid,n) for n in names}}
 name=v['name']
 if not re.fullmatch('[a-z0-9-]{1,24}',name):raise ValueError('Invalid job name')
 if op in ['status','logs','stop'] and not (private/(name+'.json')).exists():raise ValueError('Unknown job; it was not started by this arm')
 if op=='status':return {'ok':True,'name':name,**status(cid,name)}
 if op=='logs':
  def tail(path,limit=20000):
   if not path.exists():return ''
   with path.open('rb') as f:f.seek(max(0,path.stat().st_size-limit));return f.read().decode(errors='replace')
  def inspect_file(rel_str):
   rel=Path(rel_str)
   if rel.is_absolute() or not rel.parts or rel.parts[0]!='artifacts' or '..' in rel.parts:
    raise ValueError('Inspect paths relative to this workspace under artifacts/')
   target=(w/rel).resolve()
   if not target.is_relative_to(w.resolve()):raise ValueError('Requested file leaves the owned GPU workspace')
   if not target.exists():return {'path':rel_str,'exists':False}
   if target.is_dir():return {'path':rel_str,'exists':True,'children':[p.name for p in sorted(target.iterdir())[:40]]}
   st=target.stat()
   return {'path':rel_str,'exists':True,'bytes':st.st_size,'mtime_epoch':st.st_mtime,'tail':tail(target,8000)}
  reply={'ok':True,'stdout':tail(private/(name+'.out')),'stderr':tail(private/(name+'.err')),**status(cid,name)}
  if v.get('paths') is not None:
   reply['files']=[inspect_file(p) for p in v['paths'][:8]]
  if reply.get('operator_notice'):
   reply['stderr']+='\n[HOST RUNTIME NOTICE; not process stderr] '+reply['operator_notice']['message']+'\n'
  return reply
 if op=='stop':
  subprocess.run(manager('systemctl')+['stop',unit(cid,name)],check=True,capture_output=True);return {'ok':True,**status(cid,name)}
 if op!='start':raise ValueError('Unknown operation')
 path=private/(name+'.json')
 if path.exists():raise ValueError('Job name already used; inspect it and choose a new name for a new attempt')
 remaining=int(v['deadline_epoch']-time.time())
 if remaining<=10:return {'ok':False,'error':'Original research deadline expired','not_started':True}
 deployment_cfg=json.loads((BASE/'deployment.json').read_text()) if (BASE/'deployment.json').is_file() else {}
 host_label=_detect_host_label(deployment_cfg)
 if base_norm.startswith('/mnt/'):
  base_info=_validate_known_anchor(base_norm,host_label=host_label,check_access=True)
  if base_info:base_scope=base_info.get('mount_scope')
 contract_path=w/'control/JOB.json'
 contract=json.loads(contract_path.read_text()) if contract_path.exists() else {}
 owner=str(v.get('resource_owner') or contract.get('resource_owner') or cid)
 if not re.fullmatch('[a-z0-9-]{1,65}',owner):raise ValueError('Invalid resource owner')
 threads=int(v.get('threads',contract.get('threads',CPU_THREADS)));memory_gib=int(v.get('memory_gib',contract.get('memory_gib',MEMORY_GIB)))
 base_mounts=json.loads((BASE/'mounts.json').read_text())
 raw_mappings=list(base_mounts)
 if 'readonly_paths' in v:
  raw_mappings+=v['readonly_paths']
 else:
  resource_mounts=w/'control/RESOURCE_MOUNTS.json'
  if resource_mounts.is_file():raw_mappings+=json.loads(resource_mounts.read_text())
  turn_ro_mounts=w/'control/TURN_READONLY_MOUNTS.json'
  if turn_ro_mounts.is_file():raw_mappings+=json.loads(turn_ro_mounts.read_text())
 mappings=[]
 seen_targets=set()
 for m in raw_mappings:
  if isinstance(m,dict):
   src=m.get('source','')
   tgt=os.path.normpath('/'+str(m.get('target',src)).lstrip('/'))
   if src and str(src).startswith('/mnt/'):
    if m.get('optional'):
     try:_validate_known_anchor(src,host_label=host_label,check_access=True)
     except RuntimeError as exc:
      if 'does not exist' in str(exc) or 'No such file' in str(exc):continue
      raise
    else:
     _validate_known_anchor(src,host_label=host_label,check_access=True)
   elif m.get('optional') and (not src or not Path(src).exists()):continue
   if tgt in seen_targets:continue
   seen_targets.add(tgt)
   mappings.append({'source':src,'target':m.get('target',src)})
  else:
   if str(m).startswith('/mnt/'):
    _validate_known_anchor(m,host_label=host_label,check_access=True)
   tgt=os.path.normpath('/'+str(m).lstrip('/'))
   if tgt in seen_targets:continue
   seen_targets.add(tgt)
   mappings.append(m)
 mappings += [str(w/n) for n in ('control','.agents','artifacts/deps','artifacts/extra-deps') if (w/n).exists()]
 data=Path(v['data_view']) if v.get('data_view') else BASE/'data'
 if v.get('data_view'):
  if not data.is_absolute() or '..' in data.parts or data.is_relative_to(BASE/'jobs'):
   raise ValueError('Data view must be an explicit host directory')
  if str(data).startswith('/mnt/'):
   _validate_known_anchor(str(data),host_label=host_label,check_access=True)
  if not data.is_dir():
   raise ValueError('Data view is missing on target host: '+str(data))
 # Preserve the first logical link target. Resolving an intermediate dataset
 # alias here would leave that alias missing inside the new filesystem root.
 data_link=w/'data'
 target=data_link.readlink() if data_link.is_symlink() else data_link
 data_target=Path(os.path.abspath(target if target.is_absolute() else data_link.parent/target))
 writable_mounts=[str(w)]
 writable_mounts+=resolve_disk4_writable_mounts(v,contract,deployment_cfg)
 root=private/(name+'-root');root.mkdir()
 shell=private/(name+'-bash');shell.write_text(f"#!/usr/bin/python3\nimport os,sys,resource\nresource.setrlimit(resource.RLIMIT_DATA,({min(SHELL_MEMORY_GIB,memory_gib)}*1024**3,{min(SHELL_MEMORY_GIB,memory_gib)}*1024**3))\na=[x for x in sys.argv[1:] if x not in ['-l','--login']]\na=['-c' if x=='-lc' else x for x in a]\nos.execv('/opt/rsi/real-bash',['bash','--noprofile','--norc',*a])\n");shell.chmod(0o700)
 python_bin=v.get('python_bin') or contract.get('python_bin') or deployment_cfg.get('python_bin')
 if not python_bin and (w/'.venv/bin').is_dir():python_bin=str(w/'.venv/bin')
 has_opt_rsi_python=any(isinstance(m,dict) and str(m.get('target','')) in ('/opt/rsi','/opt/rsi/python','/opt/rsi/python3') for m in base_mounts)
 if not python_bin and not has_opt_rsi_python:
  for m in reversed(base_mounts):
   src=Path(m['source'] if isinstance(m,dict) else m);tgt=Path(m.get('target',src) if isinstance(m,dict) else m)
   if (src/'pyvenv.cfg').is_file() and ((src/'bin/python').exists() or (src/'bin/python3').exists()):
    python_bin=str(tgt/'bin');break
   if (src/'ml-py311/pyvenv.cfg').is_file() and ((src/'ml-py311/bin/python').exists() or (src/'ml-py311/bin/python3').exists()):
    python_bin=str(tgt/'ml-py311/bin');break
 if not python_bin and not has_opt_rsi_python:
  for m in reversed(base_mounts):
   src=Path(m['source'] if isinstance(m,dict) else m);tgt=Path(m.get('target',src) if isinstance(m,dict) else m)
   if (src/'bin/python').exists() or (src/'bin/python3').exists():
    python_bin=str(tgt/'bin');break
 python_bin=python_bin or str(w/'.venv/bin')
 j={**v,'name':name,'rootfs':str(root),'workspace':str(w),'config':'/tmp/empty-codex','python_bin':python_bin,'threads':threads,'tool_memory_gib':memory_gib,'resource_owner':owner,'seed':v.get('seed',2026101401),'readonly':mappings+[{'source':str(data),'target':str(data_target)}],'writable':writable_mounts,'socket':None,'bash':str(shell),'command':v['command'],'prompt':'','stdout':str(private/(name+'.out')),'stderr':str(private/(name+'.err'))}
 if base_scope:j['mount_scope']=base_scope
 if v.get('kaggle_input'):
  inputs=Path(v['kaggle_input'])
  if not inputs.is_relative_to(BASE/'public-reference'):raise ValueError('Kaggle input must be this project public reference')
  work=w/'artifacts/kaggle'/name;work.mkdir(parents=True,exist_ok=True)
  j['readonly'].append({'source':str(inputs),'target':'/kaggle/input'})
  j['writable'].append({'source':str(work),'target':'/kaggle/working'})
 save(path,j)
 slice_name=owner_slice(owner)
 try:
  subprocess.run(manager('systemd-run')+['--quiet','--slice='+slice_name,'--unit='+unit(cid,name),'--property=MemoryMax='+str(memory_gib)+'G','--property=CPUQuota='+str(threads*100)+'%','--property=RuntimeMaxSec='+str(remaining),'--property=TimeoutStopSec=10','--property=KillMode=control-group',str(BASE/'python/bin/python3.12'),str(BASE/'gpu52_job.py'),'launch',str(path)],check=True,capture_output=True,text=True)
 except subprocess.CalledProcessError as err:
  path.unlink(missing_ok=True)
  detail=(err.stderr or err.stdout or str(err)).strip()[-400:]
  return {'ok':False,'not_started':True,'error':f'systemd-run failed (rc={err.returncode}): {detail}'}
 subprocess.run(manager('systemctl')+['set-property','--runtime',slice_name,'CPUQuota='+str(threads*100)+'%','MemoryMax='+str(memory_gib)+'G'],check=True,capture_output=True)
 return {'ok':True,'name':name,'unit':unit(cid,name),'workspace':str(w),'deadline_epoch':v['deadline_epoch'],**status(cid,name)}

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='launch':raise SystemExit(launch(sys.argv[2]))
 try:print(json.dumps(handle(json.load(sys.stdin))))
 except subprocess.CalledProcessError as e:
  detail=(e.stderr or e.stdout or str(e)).strip()[-400:]
  print(json.dumps({'ok':False,'error':f'{e}: {detail}'}))
 except Exception as e:print(json.dumps({'ok':False,'error':str(e)}))
