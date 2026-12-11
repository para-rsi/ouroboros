"""Scan verified dataset records for exact text or ID overlap with blind inputs.

Run with the task's Python so parquet readers use its existing pyarrow.
Exit 3 on overlap, 1 on missing evidence, and 0 after scanning every data file.
"""

import csv
import json
from pathlib import Path
import sys


def parquet(path, columns=None):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        yield from batch.to_pylist()


def records(path):
    if path.suffix.lower() == ".parquet":
        yield from parquet(path)
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        suffix = path.suffix.lower()
        if suffix in (".csv", ".tsv"):
            reader = csv.DictReader(stream, delimiter="," if suffix == ".csv" else "\t", strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("missing or ambiguous dataset columns")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("malformed dataset row")
                yield row
        elif suffix in (".jsonl", ".ndjson"):
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        elif suffix == ".json":
            # Larger releases should use a record-stream format.
            if path.stat().st_size > 64 * 1024**2:
                raise ValueError("large JSON dataset requires a streaming record format")
            yield json.load(stream)
        elif suffix in (".txt", ".md", ".rst") or not suffix:
            for line in stream:
                yield line.rstrip("\r\n")
        else:
            raise ValueError("unsupported dataset file format")


def matches(value, texts, ids):
    if isinstance(value, dict):
        return any(key in ids or key in texts or matches(item, texts, ids) for key, item in value.items())
    if isinstance(value, list):
        return any(matches(item, texts, ids) for item in value)
    return (isinstance(value, str) and value in texts) or (type(value) in (str, int) and str(value) in ids)


def scan(task):
    blind = Path(task["blind"])
    text, id_column = task["text"], task["id"]
    rows = parquet(blind, [text, id_column]) if blind.suffix.lower() == ".parquet" else records(blind)
    texts, ids = set(), set()
    for row in rows:
        passage, blind_id = row[text], row[id_column]
        if not isinstance(passage, str) or not passage or type(blind_id) not in (str, int) or not str(blind_id):
            raise ValueError("invalid blind row")
        texts.add(passage)
        ids.add(str(blind_id))
    if not texts or not task["files"]:
        raise ValueError("empty blind or dataset input")
    for file in (*task["files"], *task.get("documents", ())):
        for value in records(Path(file)):
            if matches(value, texts, ids):
                return 3
    return 0


if __name__ == "__main__":
    sys.exit(scan(json.load(sys.stdin)))
