"""One bounded native Codex turn, invoked through the registered user's login shell.

Authentication remains on that machine. Only an empty per-task Codex home and the
registered workspace enter the namespace; full client installation is read-only.
"""
from pathlib import Path
import json,os,select,shlex,signal,socket,socketserver,subprocess,sys,threading,time


def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


class Route(socketserver.StreamRequestHandler):
 def handle(self):
  first=self.rfile.peek(8192).split(b'\r\n',1)[0].lower()
  codex=any(h in first for h in (b'chatgpt.com:',b'openai.com:',b'openai.com/'))
  route=self.server.routes['codex' if codex else 'public']
  with socket.create_connection(tuple(route),timeout=30) as remote:
   # peek buffered the first bytes; send those before switching to raw sockets.
   remote.sendall(self.rfile.read1(65536))
   while True:
    ready,_,_=select.select([self.request,remote],[],[],45)
    for source in ready:
     chunk=source.recv(65536)
     if not chunk:return
     (remote if source is self.request else self.request).sendall(chunk)


class Server(socketserver.ThreadingUnixStreamServer):
 daemon_threads=True


def readonly_paths(spec,binary,auth):
 ws=Path(spec['workspace'])
 required=[str(Path(binary).parent),str(ws/'control'),str(ws/'.agents'),str(ws/'data'),spec['common_runtime'],str(auth)]
 optional=[ws/'artifacts'/n for n in ('deps','extra-deps','site-packages')]
 return required+[str(path) for path in optional if path.exists()]

def run(spec):
 ws=Path(spec['workspace']);evidence=Path(spec['evidence']);evidence.mkdir(parents=True,exist_ok=False)
 if time.time()>=spec['deadline_epoch']:raise ValueError('Original deadline exhausted')
 account=Path.home();state_root=Path(spec.get('state_root',account/'.local/share/rsi-native-codex'))
 private=state_root/ws.name
 config=private/'codex-home';config.mkdir(parents=True,exist_ok=True)
 auth=account/'.codex/auth.json'
 if not auth.is_file():raise ValueError('Native login store missing')
 # No copying of account secrets or reuse of its sessions/configuration.
 if not (config/'auth.json').exists():(config/'auth.json').symlink_to(auth)
 binary=Path(spec['codex_binary']).resolve()
 if not all((binary.parent/n).is_file() for n in ('codex','codex-exec-server','codex-code-mode-host')):
  raise ValueError('Use the complete native Codex release')
 cfg='model = "gpt-6-astra"\nmodel_reasoning_effort = "high"\napproval_policy = "never"\nsandbox_mode = "danger-full-access"\nweb_search = "disabled"\n[features]\nmemories = false\nmulti_agent = false\n'
 if (ws/'control/MCP_SEARCH.json').exists():
  cfg+='\n[mcp_servers.search]\ncommand = '+json.dumps(str(ws/'artifacts/python'))+'\nargs = ['+json.dumps(str(ws/'artifacts/mcp-search/server.py'))+']\nstartup_timeout_sec = 30\ntool_timeout_sec = 420\n'
 (config/'config.toml').write_text(cfg)
 folder=private/evidence.name;folder.mkdir(parents=True,exist_ok=False)
 root=folder/'root';root.mkdir()
 shell=folder/'bash';shell.write_text("#!/usr/bin/python3\nimport os,sys\na=[x for x in sys.argv[1:] if x not in ['-l','--login']]\na=['-c' if x=='-lc' else x for x in a]\nos.execv('/opt/rsi/real-bash',['bash','--noprofile','--norc',*a])\n");shell.chmod(0o700)
 sock=Path('/run/user')/str(os.getuid())/('rsi-codex-'+str(os.getpid())+'.sock');server=Server(str(sock),Route);server.routes=spec['routes']
 threading.Thread(target=server.serve_forever,daemon=True).start()
 command=[str(binary),'exec']
 if spec.get('resume'):command+=['resume',spec['session']]
 command+=['--skip-git-repo-check','--json','-m','gpt-6-astra','-']
 readonly=readonly_paths(spec,binary,auth)
 job={'rootfs':str(root),'workspace':str(ws),'config':str(config),'python_bin':str(ws/'.venv/bin'),
      'threads':spec['threads'],'cpu_slot':spec['cpu_slot'],'tool_memory_gib':spec['memory_gib'],
      'gpu':'','readonly':readonly,'writable':[str(ws),str(config)],'socket':str(sock),
      'bash':str(shell),'command':command,'prompt':spec['prompt'],
      'environment':{'HOME':str(account),'USER':account.name}}
 save(folder/'namespace.json',job)
 argv=['unshare','--user','--map-root-user','--mount','--net','--pid','--fork','--kill-child',
       spec['python'],str(Path(__file__).with_name('namespace.py')),str(folder/'namespace.json')]
 os.environ.setdefault('XDG_RUNTIME_DIR','/run/user/'+str(os.getuid()))
 os.environ.setdefault('DBUS_SESSION_BUS_ADDRESS','unix:path='+os.environ['XDG_RUNTIME_DIR']+'/bus')
 unit='rsi-native-codex-'+ws.name+'-'+evidence.name
 argv=['systemd-run','--user','--quiet','--wait','--pipe','--collect','--unit='+unit,'--slice='+spec.get('slice_name','rsi-native-'+ws.name+'.slice'),
       '--property=MemoryMax='+str(spec['memory_gib'])+'G','--property=CPUQuota='+str(spec['threads']*100)+'%',
       '--property=RuntimeMaxSec='+str(max(1,int(spec['deadline_epoch']-time.time()))),'--property=KillMode=control-group',*argv]
 process=subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
 save(evidence/'PROCESS.json',{'pid':process.pid,'host':spec.get('host_label','remote'),'user':account.name,'unit':unit,'started_epoch':time.time(),'deadline_epoch':spec['deadline_epoch']})
 def kill():
  if process.poll() is None:
   try:os.killpg(process.pid,signal.SIGKILL)
   except ProcessLookupError:pass
 timer=threading.Timer(max(0,spec['deadline_epoch']-time.time()),kill);timer.daemon=True;timer.start()
 def errors():
  with (evidence/'stderr.log').open('w') as out:
   for line in process.stderr:out.write(line);out.flush()
 threading.Thread(target=errors,daemon=True).start()
 session=spec.get('session');completed=False;tools=0
 try:
  with (evidence/'events.jsonl').open('w') as out:
   for line in process.stdout:
    out.write(line);out.flush()
    try:event=json.loads(line)
    except ValueError:continue
    if event.get('type')=='thread.started':
     actual=event['thread_id']
     if spec.get('resume') and actual!=session:raise ValueError('Native resume changed thread')
     session=actual
     save(evidence.parent/'NATIVE_SESSION.json',{'session':session,'first_context':not spec.get('resume')})
     binding_path=ws/'control/SKILL_BINDING.json'
     if binding_path.exists():
      binding=json.loads(binding_path.read_text());binding['native_session_id']=session;save(binding_path,binding)
    if event.get('type')=='turn.completed':completed=True
    if event.get('item',{}).get('type') in ('command_execution','mcp_tool_call') and event.get('type')=='item.completed':tools+=1
  rc=process.wait()
 finally:
  timer.cancel();kill();server.shutdown();server.server_close();sock.unlink(missing_ok=True)
 result={'exit_code':rc,'completed':completed and rc==0,'session_id':session,'tool_events':tools,'ended_epoch':time.time(),'model':'gpt-6-astra','reasoning':'high'}
 save(evidence/'RESULT.json',result);return result


if __name__=='__main__':
 print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()))))
