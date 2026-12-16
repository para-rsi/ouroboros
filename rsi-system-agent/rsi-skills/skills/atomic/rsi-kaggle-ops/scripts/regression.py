#!/usr/bin/env python3
"""Offline preflight only; never uploads, submits, scores or verifies remote privacy."""
import hashlib, json, math, sys
from pathlib import Path
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
def _check_upload(it, root):
    if not isinstance(it, dict) or not it.get("resource") or it.get("visibility") != "private":
        return "must be private"
    if it.get("kind") == "kaggle-notebook":
        try:
            md = json.loads((root / it["metadata"]).read_text())
            return None if md.get("is_private") is True and md.get("is_public") in (None, False) and md.get("visibility", "private") == "private" else "invalid private visibility"
        except (KeyError, OSError, ValueError, TypeError) as e:
            return f"invalid metadata: {e}"
    return None if it.get("kind") == "other-private-resource" and it.get("config_evidence") and (root / it["config_evidence"]).is_file() else "missing private evidence"
def check(plan, root):
    d, rej, valid, ids = plan.get("direction"), {}, [], set()
    errs = (["direction must be higher or lower"] if d not in ("higher", "lower") else []) + [f"{k} required" for k in ("competition", "metric", "protocol") if not isinstance(plan.get(k), str) or not plan[k].strip()]
    errs += ["uploads must be a list"] if not isinstance(ups := plan.get("uploads"), list) else [f"uploads[{i}] {e}" for i, it in enumerate(ups) if (e := _check_upload(it, root))]
    for c in (plan.get("candidates") if isinstance(plan.get("candidates"), list) and plan.get("candidates") else (errs.append("nonempty candidates required") or [])):
        if not isinstance(cid := c.get("id") if isinstance(c, dict) else None, str) or not cid:
            errs.append("candidate needs id")
            continue
        if cid in ids:
            errs.append(f"duplicate id: {cid}")
        ids.add(cid)
        try:
            rep = json.loads((root / c["evaluation"]).read_text())
            exp = dict(candidate_id=cid, code_sha256=digest(root / c["code"]), artifact_sha256=digest(root / c["artifact"]), competition=plan["competition"], metric=plan["metric"], protocol=plan["protocol"], direction=d, kind="validation", status="complete", artifact_valid=True)
            if any(rep.get(k) != v for k, v in exp.items()) or isinstance(sc := rep.get("score"), bool) or not isinstance(sc, (int, float)) or not math.isfinite(sc):
                raise ValueError("invalid evaluation or score")
            valid.append((cid, sc))
        except (OSError, KeyError, ValueError, TypeError) as e:
            rej[cid] = str(e)
    base = next((v for v in valid if v[0] == plan.get("baseline_id")), None)
    sel = (base if (best := (max if d == "higher" else min)(valid, key=lambda v: v[1]))[1] == base[1] else best) if (base and not errs) else None
    errs += ["baseline has no valid evaluation"] if base is None else []
    return {"passed": not errs, "errors": errs, "rejected_candidates": rej, "selected_id": sel[0] if sel else None, "decision": ("baseline_fallback" if sel == base else "validation_improvement") if sel else "blocked", "public_improvement_proven": False, "remote_privacy_verified": False, "scope": "offline preflight"}
def main():
    try:
        res = check(json.loads((p := Path(sys.argv[1]).resolve()).read_text()), p.parent)
    except (IndexError, OSError, ValueError, TypeError, AttributeError) as e:
        res = {"passed": False, "errors": [str(e)]}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["passed"] else 1
if __name__ == "__main__":
    sys.exit(main())
