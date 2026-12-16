"""Scan verified dataset records for exact text or ID overlap with blind inputs."""
import csv, json, sys
from pathlib import Path
def records(path, columns=None):
    if (sfx := path.suffix.lower()) == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
            yield from batch.to_pylist()
        return
    with path.open(encoding="utf-8-sig", newline="") as s:
        if sfx in (".csv", ".tsv"):
            rd = csv.DictReader(s, delimiter="," if sfx == ".csv" else "\t", strict=True)
            if not rd.fieldnames or len(set(rd.fieldnames)) != len(rd.fieldnames):
                raise ValueError("missing or ambiguous columns")
            for row in rd:
                if None in row or None in row.values():
                    raise ValueError("malformed row")
                yield row
        elif sfx in (".jsonl", ".ndjson"):
            yield from (json.loads(ln) for ln in s if ln.strip())
        elif sfx == ".json":
            if path.stat().st_size > 67108864:
                raise ValueError("large JSON requires streaming format")
            yield json.load(s)
        elif sfx in (".txt", ".md", ".rst") or not sfx:
            yield from (ln.rstrip("\r\n") for ln in s)
        else:
            raise ValueError("unsupported dataset file format")
matches = lambda v, ts, ids: any(k in ids or k in ts or matches(x, ts, ids) for k, x in v.items()) if isinstance(v, dict) else (any(matches(x, ts, ids) for x in v) if isinstance(v, list) else ((isinstance(v, str) and v in ts) or (type(v) in (str, int) and str(v) in ids)))
def scan(task):
    blind, tc, ic, texts, ids = Path(task["blind"]), task["text"], task["id"], set(), set()
    for r in records(blind, [tc, ic]):
        p, bid = r[tc], r[ic]
        if not isinstance(p, str) or not p or type(bid) not in (str, int) or not str(bid):
            raise ValueError("invalid blind row")
        texts.add(p)
        ids.add(str(bid))
    if not texts or not task["files"]:
        raise ValueError("empty blind or dataset input")
    return 3 if any(matches(v, texts, ids) for f in (*task["files"], *task.get("documents", ())) for v in records(Path(f))) else 0
if __name__ == "__main__":
    sys.exit(scan(json.load(sys.stdin)))
