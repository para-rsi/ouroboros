"""Check a candidate return using the same parser and path rules as the Host."""
import argparse
import json
from pathlib import Path

from .contracts import check_return, digest, local_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('return_json', nargs='?', default='RETURN.json')
    args = parser.parse_args()
    try:
        workspace = args.workspace.resolve(strict=True)
        request = json.loads(local_path(workspace, args.return_json).read_text())
        _, entry = check_return(workspace, request)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')
    print(json.dumps({'valid': True, 'line_id': request['line_id'], 'entry_sha256': digest(entry)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
