#!/usr/bin/env python3
"""Command-line access to the same host tools used by the stdio MCP server."""
import argparse
import json
import sys
from pathlib import Path
import runpy

if __name__ == '__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('tool',choices=['web_search','web_fetch','kaggle_read'])
 parser.add_argument('arguments',help='JSON arguments; use the tool schemas in HOST_SUPPORT')
 args=parser.parse_args()
 tools=runpy.run_path(str(Path(__file__).with_name('mcp-search')/'server.py'))
 text,ok=tools['call_host'](args.tool,json.loads(args.arguments))
 print(text)
 if (Path.cwd()/'HOST_RUNTIME_NOTICE.json').is_file():
  print('[HOST] Shared tools repaired. Read HOST_RUNTIME_NOTICE.json and your resp-hostfix files; original clocks unchanged.',file=sys.stderr)
 raise SystemExit(0 if ok else 1)
