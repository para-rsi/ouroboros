"""Read compact discovery views of the Host's local asset inventory."""

import html
import json
from pathlib import Path
import re

from ._host import read_object

DEFAULT_CATALOG = Path("/mnt/zt/disk4/asset-catalog/ASSET_CATALOG.json")
_MODALITY_HINTS = {
    "audio": r"whisper|wav2vec|parakeet|voxtral|qwen[\w.-]*audio|speech|\baudio\b|\basr\b",
    "image": r"qwen[\w.-]*vl|llava|pixtral|internvl|vision|image|screenshot|\bocr\b",
    "video": r"\bvideo\b|streamingbench|videollama|\bmotion\b",
    "spectra": r"casmi|enveda|massbank|gnps|spectra|mass[-_ ]spec",
    "molecule": r"pubchem|molecul|\bsmiles\b|drugbank",
    "text": (r"forcausallm|gpt[\W_]|\bnllb\b|m2m_100|llama|deepseek|qwen|gemma|mistral"
             r"|\bglm\b|\btext\b|wikipedia|\bcorpus\b"),
}


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _locations(row: dict) -> dict[str, str]:
    paths = row.get("host_paths")
    hosts = {key.lower(): path for key, path in paths.items()
             if isinstance(path, str) and path} if isinstance(paths, dict) else {}
    host, path = row.get("host"), row.get("asset_path")
    if isinstance(host, str) and isinstance(path, str) and path:
        hosts.setdefault(host.lower(), path)
    return dict(sorted(hosts.items()))


class AssetCatalog:
    def __init__(self, path: str | Path = DEFAULT_CATALOG, *, blind_mode: bool):
        if type(blind_mode) is not bool:
            raise ValueError("Expected a boolean blind mode")
        self.path = Path(path)
        self.blind_mode = blind_mode

    def search(
        self, *, query: str = "", modality: str | None = None, kind: str | None = None,
        host: str | None = None, path_contains: str = "", min_bytes: int | None = None,
        max_bytes: int | None = None, limit: int = 20,
    ) -> dict:
        if self.blind_mode:
            raise PermissionError("Asset catalog is disabled for blind and replay tasks")
        if (not all(isinstance(value, str) for value in (query, path_contains))
                or any(value is not None and not isinstance(value, str) for value in (modality, host))):
            raise ValueError("Asset search filters must be strings")
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Expected a result limit from 1 to 100")
        if kind not in (None, "model", "dataset"):
            raise ValueError("Expected model or dataset")
        for size in (min_bytes, max_bytes):
            if size is not None and (type(size) is not int or size < 0):
                raise ValueError("Size bounds must be nonnegative bytes")
        if min_bytes is not None and max_bytes is not None and min_bytes > max_bytes:
            raise ValueError("Minimum size exceeds maximum size")
        terms = query.casefold().split()
        if modality is not None:
            modality = modality.strip().casefold()
            if modality not in {*_MODALITY_HINTS, "unknown"}:
                raise ValueError("Unknown modality filter")
        host = host.casefold() if host else None
        path_contains = path_contains.casefold()
        catalog = read_object(self.path, "asset catalog")

        matches = []
        for row_kind in ("model", "dataset"):
            if kind is not None and row_kind != kind:
                continue
            rows = catalog.get(row_kind + "s")
            if not isinstance(rows, list):
                raise ValueError("Asset catalog is missing its model or dataset inventory")
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("name"), str):
                    continue
                locations = _locations(row)
                if not locations:
                    continue
                selected = {h: p for h, p in locations.items()
                            if (host is None or h == host) and path_contains in p.casefold()}
                if not selected:
                    continue
                size = row.get("size_bytes")
                size = size if type(size) is int and size >= 0 else None
                if min_bytes is not None and (size is None or size < min_bytes):
                    continue
                if max_bytes is not None and (size is None or size > max_bytes):
                    continue

                fields = ("name", "model_type", "architectures", "topics", "relative_path", "format")
                description = " ".join(value for field in fields for value in _strings(row.get(field))).casefold()
                modalities = [name for name, pattern in _MODALITY_HINTS.items() if re.search(pattern, description)]
                modalities = modalities or ["unknown"]
                if modality is not None and modality not in modalities:
                    continue
                searchable = " ".join((description, *[p.casefold() for p in selected.values()]))
                if any(term not in searchable for term in terms):
                    continue
                matches.append({
                    "kind": row_kind, "name": row["name"], "modalities": modalities,
                    "size_bytes": size, "host_paths": selected, "format": _strings(row.get("format")),
                    "complete": row.get("complete") if type(row.get("complete")) is bool else None,
                    "safety_note": row.get("safety_note") if row.get("safety_note") in
                    ("needs_license_check", "needs_license_and_leak_check") else None,
                })
        matches.sort(key=lambda row: (row["complete"] is not True, row["kind"], row["name"].casefold(),
                                      next(iter(row["host_paths"].values()))))
        return {"matches": len(matches), "results": matches[:limit]}


def render_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))


def render_markdown(result: dict) -> str:
    def cell(value: str) -> str:
        return html.escape(" ".join(value.split())).replace("|", "&#124;")

    rows = [f"{len(result['results'])} of {result['matches']} matches", "",
            "| Asset | Modality | Size (GiB) | Host and path |",
            "| --- | --- | ---: | --- |"]
    for row in result["results"]:
        name = cell(f"{row['name']} ({row['kind']})")
        size = "—" if row["size_bytes"] is None else f"{row['size_bytes'] / (1024**3):.2f}"
        paths = "<br>".join(cell(f"{host} {path}") for host, path in row["host_paths"].items())
        rows.append(f"| {name} | {', '.join(row['modalities'])} | {size} | {paths} |")
    return "\n".join(rows) + "\n"
