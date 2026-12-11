"""Campaign-only fix for transferring directories through the shared artifacts link."""
import subprocess
from pathlib import Path
from rsi_ml.remote_gpu import RemoteGPU, relative_path


class CampaignRemoteGPU(RemoteGPU):
    def transfer(self, op, paths):
        for value in paths:
            relative = relative_path(value)
            if relative.split('/')[0] not in ['artifacts', '.venv'] and op == 'pull':
                raise ValueError('Pull artifacts or workspace packages, not controller files')
            local = self.workspace / relative
            if op == 'push':
                if not local.exists():
                    raise ValueError('Missing local source: ' + relative)
                if local.is_dir():
                    self.request({'op': 'mkdir', 'path': relative})
                    source = str(local) + '/'
                    destination = f'{self.host}:{self.remote_work}/{relative}/'
                else:
                    self.request({'op': 'mkdir', 'path': str(Path(relative).parent)})
                    source = str(local)
                    destination = f'{self.host}:{self.remote_work}/{relative}'
                flags = ['--copy-links']
            else:
                local.parent.mkdir(parents=True, exist_ok=True)
                source = f'{self.host}:{self.remote_work}/{relative}'
                destination = str(local.parent) + '/'
                flags = ['--keep-dirlinks']
            subprocess.run(['rsync', '-a', '-s', *flags, '--', source, destination],
                           check=True, capture_output=True, text=True, timeout=600)
        return {'ok': True, 'operation': op, 'paths': paths}
