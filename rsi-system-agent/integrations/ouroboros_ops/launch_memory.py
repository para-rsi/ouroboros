"""Kaggle live: verify and freeze explicitly requested historical memory inputs."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import fcntl, shutil
from math import isfinite
from pathlib import Path
from integrations.ouroboros_core._contracts import stored_path, verify_delivery
from integrations.ouroboros_core._host import identifier, read_object
from integrations.ouroboros_core.memory import verify_merged_memory
from integrations.ouroboros_core.profile import validate_dev_brief_next_path
from integrations.ouroboros_core.progress import delivery_passed
U_LOCAL_CURRENT_SCHEMA, PUBLISH_STATE_SCHEMA, CURRENT_POINTER_FILENAME, GENERATIONS_DIRNAME, MEMORY_CONTRACT_VERSION = "u-local-current-v1", "post-run-publish-state-v1", "CURRENT.json", "generations", "memory-v2"
u_local_publish_lock_path = lambda u_root: Path(u_root).parent / f".{Path(u_root).name}.publish.lock"
def _req(ok, why):
    if not ok:
        raise ValueError(why)
@contextmanager
def u_local_shared_lock(u_root):
    if not (lp := u_local_publish_lock_path(u_root)).is_file() or lp.is_symlink():
        yield
        return
    with lp.open("rb") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
def u_local_root_for_path(path):
    return None if path is None else (p if (p := Path(path)).name == "u-local" else (p.parent if p.parent.name == "u-local" else (p.parent.parent.parent if p.parent.parent.name == GENERATIONS_DIRNAME and p.parent.parent.parent.name == "u-local" else None)))
def resolve_u_local_generation(u_root):
    _req((u := Path(u_root)).is_dir() and not u.is_symlink(), "missing u-local dir")
    if not ((ptr := u / CURRENT_POINTER_FILENAME).exists() or ptr.is_symlink()):
        return u, None
    _req(ptr.is_file() and not ptr.is_symlink(), "invalid current pointer")
    doc = read_object(ptr, "u-local current pointer")
    gid = doc.get("generation_id")
    _req(doc.get("schema") == U_LOCAL_CURRENT_SCHEMA and isinstance(gid, str) and bool(gid) and ":" not in gid and identifier(gid) == gid and doc.get("generation_rel") == f"{GENERATIONS_DIRNAME}/{gid}", "invalid current pointer")
    pl = u / GENERATIONS_DIRNAME / gid
    _req(pl.is_dir() and not pl.is_symlink() and pl.resolve(strict=True) == (u.resolve(strict=True) / GENERATIONS_DIRNAME / gid), "invalid generation dir")
    return pl, gid
def validate_u_local_publish_state(u_root, parts):
    if not ((rev := Path(u_root) / "PUBLISH_STATE.json").exists() or rev.is_symlink()):
        return
    _req(rev.is_file() and not rev.is_symlink(), "invalid publication state")
    fl, ps = read_object(rev, "publication state"), set(parts or ())
    _req(("schema" not in fl or fl.get("schema") == PUBLISH_STATE_SCHEMA) and not fl.get("revoked") and ("tree" not in ps or not fl.get("tree_revoked")) and (not (ps & {"delivery", "assets"}) or not fl.get("assets_revoked")) and all(not fl.get(p + "_revoked") for p in ps - {"tree", "brief", "materials", "delivery", "skills", "assets"}), "withdrawn source")
def validate_u_local_artifact_path(path, *, part):
    if path is None or (u_root := u_local_root_for_path(p := Path(path))) is None:
        return None if path is None else Path(path)
    with u_local_shared_lock(u_root):
        validate_u_local_publish_state(u_root, (part,))
        _req(p.resolve(strict=True) == (resolve_u_local_generation(u_root)[0] / p.name).resolve(strict=True), f"{part} path mismatch")
    return p
@dataclass
class Memory:
    summary: dict = field(default_factory=dict)
    mounts: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    skills: list = field(default_factory=list)
    champion: Path | None = None
    handoff: dict | None = None
    pinned_u_local_sources: list = field(default_factory=list)
    @contextmanager
    def freeze_lock(self):
        with ExitStack() as st:
            [st.enter_context(u_local_shared_lock(u)) for u in sorted({Path(p["u_root"]).resolve() for p in self.pinned_u_local_sources})]
            for p in self.pinned_u_local_sources:
                validate_u_local_publish_state(p["u_root"], p["parts"])
                pl, gid = resolve_u_local_generation(p["u_root"])
                _req(gid == p["generation_id"] and pl.resolve(strict=True) == Path(p["payload_dir"]).resolve(strict=True), "generation changed")
            yield
    def stage(self, public):
        for rel, src in self.files.items():
            (dst := Path(public) / rel).parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            shutil.copyfile(src, dst), dst.chmod(0o444)
    def frozen_mounts(self, run, *, resume=False):
        mounts = self.mounts.copy()
        for target, source in self.mounts.items():
            if Path(source).name == "readonly_notes_bundle":
                dst = Path(run) / "memory-materials" / identifier(Path(target).name)
                if not resume:
                    shutil.copytree(source, dst), [i.chmod(0o555 if i.is_dir() else 0o444) for i in (dst, *dst.rglob("*"))]
                _req(dst.is_dir(), "missing frozen notes bundle")
                mounts[target] = dst
        return mounts
    def opening(self):
        return "" if not self.summary else "\n".join(["\n## Explicit Memory Context", *(["Frozen memory files under /inputs/gen2: " + ", ".join(sorted(self.files))] if self.files else []), *([str(self.handoff["note"])] if self.handoff and self.handoff.get("note") else [])]) + "\n"
def _delivery(private, u_payload, rid, ruler, item, binding):
    sup = item.get("delivery")
    _req(isinstance(sup, dict), "no approved delivery")
    p = read_object(u_payload / "T0_PROMOTION.json", "promotion")
    c, d = p.get("promoted_candidate") or {}, binding.lock.direction
    _req(p.get("action") == "promote" and p.get("run_id") == rid and p.get("lane") == "live" and p.get("task") == "kaggle" and p.get("allow_live_export") is True and p.get("metric") == binding.task.metric and p.get("direction") == d and ruler and ruler == p.get("semantic_ruler_id") == c.get("ruler_id"), "unverified promotion")
    [_req(sup.get(k) == (p if k in ("direction", "metric") else c)[k], "delivery mismatch " + k) for k in ("candidate_id", "artifact_sha", "entry_sha256", "dev_score", "ruler_id", "metric", "direction")]
    cid, seal, receipt = identifier(c["candidate_id"]), read_object(u_payload / "SEAL_RECEIPT.json", "seal"), read_object(private / "host/FINAL_SELECTION_RECEIPT.json", "final selection")
    score, lb = c["dev_score"], c["public_lb_score"]
    _req(all(type(x) in (int, float) and isfinite(x) for x in (score, lb)) and c.get("public_lb_verified") is True and seal.get("verified") is True and seal.get("winner_id") == cid and seal.get("public_lb_score") == lb and cid in receipt["refs"], "unverified winner")
    _req(binding.t0_dev_score is not None and d * (score - binding.t0_dev_score) > 0, "no improvement over locked DEV baseline")
    _req(binding.task.verified_t0_lb is None or d * (lb - binding.task.verified_t0_lb) >= 0, "verified LB regression")
    ident, row, lk = receipt["seats"][cid], read_object(private / "host/eval" / f"{cid}.json", "scored candidate"), binding.schema.document
    _req(row.get("id") == cid and row.get("state") == "scored" and row.get("identity") == ident and row.get("dev_score") == score and delivery_passed(row.get("delivery")) and row.get("metric") == binding.task.metric and row.get("fold") == lk["fold"] and row.get("seed") == lk["seed"] and ident["entry"] == binding.task.t0_entry and ident["sha256"] == c["artifact_sha"] and ident["entry_sha256"] == c["entry_sha256"], "candidate receipt mismatch")
    verify_delivery(src := stored_path(private / "host", cid, ident), ident)
    return src, dict(source_id=item["source_id"], candidate_id=cid, dev_score=score, public_lb_score=lb, artifact_sha=c["artifact_sha"], entry_sha256=c["entry_sha256"], reason="verified_same_ruler", fallback_to_startpoint=False)
def resolve(args, binding, handoff_loader):
    profile, plan = getattr(args, "_profile", None) or {}, Memory()
    if not profile.get("memory"):
        return plan
    mem, task = profile["memory"], binding.task
    _req(isinstance(profile.get("memory_bindings"), list), "explicit memory requires memory_bindings")
    _req(task.competition == profile["target"]["competition_or_board"], "target mismatch")
    trees, briefs, warns, sums, deliv = {}, [], [], [], dict(source_id=None, reason="contract_startpoint", fallback_to_startpoint=True, dev_score=binding.t0_dev_score, public_lb_score=task.verified_t0_lb)
    for src, b in zip(mem["sources"], profile["memory_bindings"], strict=True):
        sid, parts, rid = src["source_id"], src["parts"], b.get("run_id")
        [_req(not b.get(fn) or pt in parts, "unselected " + pt) for pt, fn in (("tree", "tree_path"), ("brief", "brief_path"), ("materials", "materials"), ("skills", "skills"))]
        u_root = u = gid = ruler = priv = None
        sums.append(sm := dict(source_id=sid, run_id=rid, parts=parts, bound_parts=list(parts), missing_reasons={}))
        if rid:
            priv = Path(args.state_root) / identifier(rid)
            st, cfg = read_object(priv / "RUN.json", "source run state"), read_object(priv / "JUDGE.json", "source judge config")
            _req(st.get("run_id") == rid and st.get("phase") == "sealed" and st.get("writer_exited_at") and cfg.get("task") == "kaggle" and st.get("run_path") and sid in ("run:" + rid, "handoff:" + str(b.get("handoff_id"))), "invalid source run")
            _req(all(cfg["kaggle"].get(k) == getattr(task, k) for k in ("competition", "type", "metric", "direction", "fixed_split", "scorer_entrypoint")), "incompatible ruler")
            u_root = Path(st["run_path"]) / "u-local"
            with u_local_shared_lock(u_root):
                validate_u_local_publish_state(u_root, parts)
                u, gid = resolve_u_local_generation(u_root)
                rep = read_object(u / "U_REPORT.json", "source report")
                _req(rep.get("task") == "kaggle" and rep.get("lane") == "live" and rep.get("run_id") == rid and rep.get("status") in ("ok", "degraded"), "source report mismatch")
                if "tree" in parts:
                    pub = read_object(u / "PUBLISH_META.json", "tree publication")
                    _req(pub.get("run_id") == rid and pub.get("competition") == task.competition and pub.get("line") == "kaggle" and pub.get("sealed") is True and pub.get("publish_authorized") is True, "unpublished tree")
            ruler = rep.get("semantic_ruler_id")
            plan.pinned_u_local_sources.append({"u_root": u_root, "payload_dir": u, "generation_id": gid, "parts": tuple(parts)})
        else:
            _req(sid == "sp:" + (args._startpoint_id or ""), "startpoint mismatch")
        ho = handoff_loader(args, b, u) if b.get("handoff_id") else None
        if "tree" in parts:
            _req(u and b.get("tree_path") == str(u / "TREE_NEXT.md") and ruler and (tp := Path(b["tree_path"])).is_file() and tp.resolve() == tp, "tree binding")
            trees[sid] = tp, ruler
        if "brief" in parts:
            _req(u and b.get("brief_path") == str(u / "DEV_BRIEF_NEXT.md") and (bp := Path(validate_dev_brief_next_path(b["brief_path"]))).is_file() and bp.resolve() == bp, "brief binding")
            briefs.append(bp)
            len(briefs) > 1 and plan.files.__setitem__(f"history/{rid}/DEV_BRIEF_NEXT.md", bp)
        if "skills" in parts:
            _req(ho and b["skills"] == [ho["skill"]], "unregistered skill")
            plan.skills.append(Path(ho["skill"]))
        if "materials" in parts:
            _req(b.get("materials"), "no bound materials")
            for m in b["materials"]:
                mnt, sp = identifier(m["mount"]), Path(m["path"])
                reg = ho and mnt == ho["mount_name"] and str(sp) == ho["public_dir"]
                _req((reg or (u and sp == u / "readonly_notes_bundle") or (not rid and str(sp) == (task.readonly or {}).get(mnt))) and sp.resolve(strict=True) == sp and mnt not in ("gen2", "tools", "skills", "pi-extensions") and "/inputs/" + mnt not in plan.mounts, "invalid materials")
                sp.name == "readonly_notes_bundle" and _req(sp.is_dir() and not any(p.is_symlink() for p in sp.rglob("*")), "invalid notes bundle")
                plan.mounts["/inputs/" + mnt] = sp
                if reg and "skills" in parts:
                    plan.handoff = ho
        if "delivery" in parts and rid and mem["delivery_mode"] == "manual":
            sm["bound_parts"].remove("delivery"), sm["missing_reasons"].__setitem__("delivery", "manual_startpoint")
        if "delivery" in parts and rid and mem["delivery_mode"] == "best_selected":
            try:
                _req(args._startpoint_mode == "warm" and not task.workspace_snapshot and not args._startpoint_path, "delivery requires warm contract")
                path, cand = _delivery(priv, u, rid, ruler, b, binding)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                rsn = str(exc) if isinstance(exc, ValueError) else "incomplete delivery"
                sm["bound_parts"].remove("delivery"), sm["missing_reasons"].__setitem__("delivery", rsn), warns.append(f"{sid}: {rsn}")
                not plan.champion and deliv.__setitem__("reason", rsn)
            else:
                if not plan.champion or binding.lock.direction * (cand["dev_score"] - deliv["dev_score"]) > 0:
                    plan.champion, deliv = path, cand
    _req(args.dev_brief == (briefs[0] if briefs else None), "mismatched brief")
    conflicts = 0
    if len(trees) > 1:
        _req(args.tree and str(args.tree) == profile.get("memory_tree_path"), "merged tree required")
        merged = verify_merged_memory(args.tree, mem["sources"], trees, task="kaggle")
        plan.files.update(merged["volumes"])
        conflicts = merged["conflict_count"]
    else:
        _req(not profile.get("memory_tree_path") and args.tree == next((p for p, _ in trees.values()), None), "mismatched tree")
    plan.summary = dict(mode="explicit", files=list(plan.files), sources=sums, stripped_cache_mounts=getattr(args, "_excluded_carryover_mounts", []), delivery_mode=mem["delivery_mode"], delivery=deliv, merged_tree=dict(enabled=bool(trees), source_count=len(trees), source_ids=list(trees), conflict_count=conflicts), warnings=warns)
    return plan
def bind_champion(t0, delivery):
    ident = t0["identity"]
    _req(ident["sha256"] == delivery["artifact_sha"] and ident["entry_sha256"] == delivery["entry_sha256"], "work seed changed")
    t0.update(dev_score=delivery["dev_score"], verified_lb=delivery["public_lb_score"], inherited_delivery=delivery, artifact_role="verified_inherited_delivery", delivery={"baseline": "verified_inherited_delivery", "prior_delivery": True})
def restore(args, frozen):
    prof = args._profile
    [_req(prof.get(k) == frozen.get(k), "resume selection drift") for k in ("memory", "memory_bindings", "memory_tree_path")]
    _req(bool(frozen.get("memory_summary")), "missing frozen memory selection")
    plan, pub = Memory(summary=frozen["memory_summary"]), Path(args.run_dir) / "public-config"
    for rel in plan.summary["files"]:
        _req((p := pub / rel).is_file() and not p.is_symlink(), "incomplete frozen memory")
        plan.files[rel] = p
    [_req((pub / fn).is_file(), f"missing frozen {fn}") for flag, fn in ((args.tree, "TREE.md"), (args.dev_brief, "DEV_BRIEF.md")) if flag]
    for b in frozen["memory_bindings"]:
        plan.skills.extend(Path(s) for s in (b.get("skills") or []))
        plan.mounts.update({"/inputs/" + m["mount"]: Path(m["path"]) for m in (b.get("materials") or [])})
    if frozen.get("memory_cli"):
        plan.handoff = dict(cli=frozen["memory_cli"], note="")
    return plan
