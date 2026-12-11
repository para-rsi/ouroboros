"""Read local source spans and acknowledge model-authored interpretation separately."""
import argparse,json,time
from pathlib import Path

def read_json(p): return json.loads(Path(p).read_text())
def append(p,obj):
    with Path(p).open('a') as f:f.write(json.dumps(obj,ensure_ascii=False)+'\n')
def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()] if Path(p).exists() else []
def complete(job,source):
    size=len(Path(source['path']).read_text(errors='replace'))
    spans=sorted((x['start'],x['end']) for x in rows(job/'EXPOSURE.jsonl') if x['source_id']==source['id'])
    end=0
    for a,b in spans:
        if a>end:break
        end=max(end,b)
    return end>=size

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True,type=Path)
    sub=ap.add_subparsers(dest='action',required=True)
    sub.add_parser('pending')
    r=sub.add_parser('read');r.add_argument('source_id');r.add_argument('--start',type=int,default=0);r.add_argument('--chars',type=int,default=18000)
    a=sub.add_parser('ack');a.add_argument('source_id');a.add_argument('--summary',required=True);a.add_argument('--nodes',nargs='*',default=[]);a.add_argument('--gap',default='')
    args=ap.parse_args();job=args.job.resolve();sources=read_json(job/'SOURCES.json')['sources'];byid={s['id']:s for s in sources}
    if args.action=='pending':
        latest={x['source_id']:x for x in rows(job/'READING.jsonl')}
        done={ident for ident,item in latest.items() if item['status']=='reviewed'}
        for s in sources:
            if s.get('required',True) and s['id'] not in done:print(json.dumps(s,ensure_ascii=False))
        return
    s=byid[args.source_id]
    if args.action=='read':
        body=Path(s['path']).read_text(errors='replace');end=min(len(body),args.start+min(args.chars,40000))
        if args.start<0 or args.start>len(body):raise ValueError('Invalid source span')
        append(job/'EXPOSURE.jsonl',{'source_id':s['id'],'start':args.start,'end':end,'time':time.time()})
        print(json.dumps({'source_id':s['id'],'kind':s['kind'],'path':s['path'],'chars_total':len(body),'start':args.start,'end':end,'more':end<len(body)},ensure_ascii=False));print(body[args.start:end])
    else:
        if len(args.summary.strip())<12:raise ValueError('Record an actual interpretation, not a read marker')
        fully=complete(job,s)
        append(job/'READING.jsonl',{'source_id':s['id'],'status':'reviewed' if fully and not args.gap else 'partial','summary':args.summary,'node_ids':args.nodes,'gap':args.gap,'time':time.time()})
        print('reviewed' if fully and not args.gap else 'partial; source remains pending')
if __name__=='__main__':main()
