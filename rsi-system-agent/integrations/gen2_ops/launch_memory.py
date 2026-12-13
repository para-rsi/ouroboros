"""Kaggle live: verify only explicitly requested historical inputs, before staging."""
from dataclasses import dataclass, field
import json
from math import isfinite
from pathlib import Path
import shutil

from integrations.gen2_thin.memory import verify_merged_memory
from integrations.gen2_thin._contracts import stored_path, verify_delivery
from integrations.gen2_thin._host import identifier, read_object
from integrations.gen2_thin.profile import validate_dev_brief_next_path
from integrations.gen2_thin.progress import delivery_passed


@dataclass
class Memory:
    summary: dict = field(default_factory=dict)
    mounts: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    skills: list = field(default_factory=list)
    champion: Path | None = None
    handoff: dict | None = None

    def stage(self, public):
        for rel, src in self.files.items():
            dst = public / rel
            dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            dst.chmod(0o444)

    def frozen_mounts(self, run, *, resume):
        # U-Local can be re-published while the new run is active. Keep that small
        # input local to this run. Contract resources and pinned releases stay read-only.
        mounts = self.mounts.copy()
        for target, source in self.mounts.items():
            if source.name != "readonly_notes_bundle":
                continue
            dst = run / "memory-materials" / identifier(Path(target).name)
            if not resume:
                shutil.copytree(source, dst)
                for item in (dst, *dst.rglob("*")):
                    item.chmod(0o555 if item.is_dir() else 0o444)
            _require(dst.is_dir(), "missing frozen notes bundle")
            mounts[target] = dst
        return mounts

    def opening(self):
        if not self.summary:
            return ""
        evidence = ["/inputs/gen2/" + k for k in self.files] + sorted(self.mounts)
        if self.handoff:
            evidence.append(self.handoff["note"])
        return ("\n本轮显式继承（历史分与本轮结果分列）：\n"
                + json.dumps(self.summary, ensure_ascii=False) + "\n" + "\n".join(evidence) + "\n")


def _require(ok, why):
    if not ok:
        raise ValueError("memory: " + why)


def _same_ruler(task, old):
    for key in ("competition", "type", "metric", "direction", "fixed_split", "scorer_entrypoint"):
        _require(old.get(key) == getattr(task, key), "incompatible " + key)
    if task.type == "direct_zip":
        src, dst = old.get("direct_zip") or {}, task.direct_zip
        for key in ("fold", "seed", "salts", "tracks", "tolerance", "delivery_entrypoint", "validation_script"):
            _require(src.get(key) == dst.get(key), "incompatible direct_zip " + key)
    # Split and scorer bytes are already covered by each Host validation lock.
    if old.get("validation_root") != task.validation_root:
        a = read_object(Path(old["validation_root"]) / "VALIDATION_LOCK.json", "source validation lock")
        b = read_object(Path(task.validation_root) / "VALIDATION_LOCK.json", "target validation lock")
        for key in (task.scorer_entrypoint, task.fixed_split, (task.direct_zip or {}).get("delivery_entrypoint")):
            if key:
                _require(a["sha256"].get(key) and a["sha256"][key] == b["sha256"].get(key),
                         "different locked split or scorer")


def _source(private, rid, task, parts):
    state = read_object(private / "RUN.json", "source state")
    _require(state.get("run_id") == rid and state.get("phase") == "sealed" and state.get("writer_exited_at"),
             "unsealed source")
    judge = read_object(private / "JUDGE.json", "source policy")
    _require(judge.get("task") == "kaggle", "wrong lane")
    _same_ruler(task, judge["kaggle"])
    run = Path(state["run_path"])
    _require(run.name == rid, "source path mismatch")
    u = run / "u-local"
    rev = u / "PUBLISH_STATE.json"
    if rev.exists():
        flags = read_object(rev, "publication state")
        _require(not flags.get("revoked") and not any(flags.get(p + "_revoked") for p in parts), "withdrawn source")
    report = read_object(u / "U_REPORT.json", "source report")
    _require(report.get("task") == "kaggle" and report.get("lane") == "live" and report.get("run_id") == rid
             and report.get("status") in ("ok", "degraded"), "source report mismatch")
    if "tree" in parts:
        pub = read_object(u / "PUBLISH_META.json", "tree publication")
        _require(pub.get("run_id") == rid and pub.get("competition") == task.competition
                 and pub.get("line") == "kaggle" and pub.get("sealed") is True
                 and pub.get("publish_authorized") is True, "unpublished tree")
    return u, report.get("semantic_ruler_id")


def _delivery(private, u, rid, ruler, item, binding):
    supplied = item.get("delivery")
    _require(isinstance(supplied, dict), "no approved delivery")
    p = read_object(u / "T0_PROMOTION.json", "promotion")
    c = p.get("promoted_candidate") or {}
    direction = binding.lock.direction
    _require(p.get("action") == "promote" and p.get("run_id") == rid and p.get("lane") == "live"
             and p.get("task") == "kaggle" and p.get("allow_live_export") is True
             and p.get("metric") == binding.task.metric and p.get("direction") == direction
             and ruler and ruler == p.get("semantic_ruler_id") == c.get("ruler_id"), "unverified promotion")
    for key in ("candidate_id", "artifact_sha", "entry_sha256", "dev_score", "ruler_id", "metric", "direction"):
        _require(supplied.get(key) == (p if key in ("direction", "metric") else c)[key], "delivery mismatch " + key)
    cid = identifier(c["candidate_id"])
    seal = read_object(u / "SEAL_RECEIPT.json", "seal")
    receipt = read_object(private / "host/FINAL_SELECTION_RECEIPT.json", "final selection")
    score, lb = c["dev_score"], c["public_lb_score"]
    _require(all(type(x) in (int, float) and isfinite(x) for x in (score, lb))
             and c.get("public_lb_verified") is True and seal.get("verified") is True
             and seal.get("winner_id") == cid and seal.get("public_lb_score") == lb
             and cid in receipt["refs"], "unverified winner")
    _require(binding.t0_dev_score is not None and direction * (score - binding.t0_dev_score) > 0,
             "no improvement over locked DEV baseline")
    prior_lb = binding.task.verified_t0_lb
    _require(prior_lb is None or direction * (lb - prior_lb) >= 0, "verified LB regression")
    identity = receipt["seats"][cid]
    row = read_object(private / "host/eval" / (cid + ".json"), "scored candidate")
    locked = binding.schema.document
    _require(row.get("id") == cid and row.get("state") == "scored" and row.get("identity") == identity
             and row.get("dev_score") == score and delivery_passed(row.get("delivery"))
             and row.get("metric") == binding.task.metric and row.get("fold") == locked["fold"]
             and row.get("seed") == locked["seed"], "candidate receipt or scorer mismatch")
    _require(identity["entry"] == binding.task.t0_entry and identity["sha256"] == c["artifact_sha"]
             and identity["entry_sha256"] == c["entry_sha256"], "artifact receipt mismatch")
    source = stored_path(private / "host", cid, identity)
    verify_delivery(source, identity)
    return source, dict(source_id=item["source_id"], candidate_id=cid, dev_score=score, public_lb_score=lb,
                        artifact_sha=c["artifact_sha"], entry_sha256=c["entry_sha256"],
                        reason="verified_same_ruler", fallback_to_startpoint=False)


def resolve(args, binding, handoff_loader):
    profile = getattr(args, "_profile", None) or {}
    plan = Memory()
    if "memory" not in profile:
        return plan
    memory = profile["memory"]
    task = binding.task
    _require(task.competition == profile["target"]["competition_or_board"], "target mismatch")
    trees, briefs, warnings = {}, [], []
    summaries = []
    delivery = dict(source_id=None, reason="contract_startpoint", fallback_to_startpoint=True,
                    dev_score=binding.t0_dev_score, public_lb_score=task.verified_t0_lb)
    for src, b in zip(memory["sources"], profile["memory_bindings"], strict=True):
        sid, parts = src["source_id"], src["parts"]
        for part, field_name in (("tree", "tree_path"), ("brief", "brief_path"),
                                 ("materials", "materials"), ("skills", "skills")):
            _require(not b.get(field_name) or part in parts, "unselected " + part)
        rid, u, ruler = b.get("run_id"), None, None
        summary = dict(source_id=sid, run_id=rid, parts=parts, bound_parts=list(parts), missing_reasons={})
        summaries.append(summary)
        if rid:
            private = Path(args.state_root) / identifier(rid)
            u, ruler = _source(private, rid, task, parts)
            _require(sid in ("run:" + rid, "handoff:" + str(b.get("handoff_id"))), "source id mismatch")
        else:
            _require(sid == "sp:" + (args._startpoint_id or ""), "startpoint mismatch")
        handoff = None
        if b.get("handoff_id"):
            _require(rid and sid == "handoff:" + b["handoff_id"], "unbound handoff")
            handoff = handoff_loader(args, b, u)
        if "tree" in parts:
            _require(u and b.get("tree_path") == str(u / "TREE_NEXT.md") and ruler, "tree binding")
            tree = Path(b["tree_path"])
            _require(tree.is_file() and tree.resolve() == tree, "missing tree")
            trees[sid] = tree, ruler
        if "brief" in parts:
            _require(u and b.get("brief_path") == str(u / "DEV_BRIEF_NEXT.md"), "brief binding")
            brief = Path(validate_dev_brief_next_path(b["brief_path"]))
            _require(brief.is_file() and brief.resolve() == brief, "missing brief")
            briefs.append(brief)
            if len(briefs) > 1:
                plan.files[f"history/{rid}/DEV_BRIEF_NEXT.md"] = brief
        if "skills" in parts:
            _require(handoff and b["skills"] == [handoff["skill"]], "unregistered skill")
            plan.skills.append(Path(handoff["skill"]))
        if "materials" in parts:
            _require(b.get("materials"), "no bound materials")
            for m in b["materials"]:
                mount = identifier(m["mount"])
                source = Path(m["path"])
                registered = handoff and mount == handoff["mount_name"] and str(source) == handoff["public_dir"]
                _require(registered or (u and source == u / "readonly_notes_bundle")
                         or (not rid and str(source) == (task.readonly or {}).get(mount)), "unregistered materials")
                _require(source.resolve(strict=True) == source and mount not in ("gen2", "tools", "skills", "pi-extensions")
                         and "/inputs/" + mount not in plan.mounts, "material path or mount collision")
                if source.name == "readonly_notes_bundle":
                    _require(source.is_dir() and not any(p.is_symlink() for p in source.rglob("*")),
                             "invalid notes bundle")
                plan.mounts["/inputs/" + mount] = source
                if registered and "skills" in parts:
                    plan.handoff = handoff
        if "delivery" in parts and rid and memory["delivery_mode"] == "manual":
            summary["bound_parts"].remove("delivery")
            summary["missing_reasons"]["delivery"] = "manual_startpoint"
        if "delivery" in parts and rid and memory["delivery_mode"] == "best_selected":
            try:
                _require(args._startpoint_mode == "warm" and not task.workspace_snapshot and not args._startpoint_path,
                         "delivery requires a warm contract")
                path, candidate = _delivery(private, u, rid, ruler, b, binding)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "incomplete delivery"
                summary["bound_parts"].remove("delivery")
                summary["missing_reasons"]["delivery"] = reason
                warnings.append(f"{sid}: {reason}")
                if not plan.champion:
                    delivery["reason"] = reason
            else:
                if not plan.champion or binding.lock.direction * (candidate["dev_score"] - delivery["dev_score"]) > 0:
                    plan.champion, delivery = path, candidate
    _require(args.dev_brief == (briefs[0] if briefs else None), "unselected or mismatched brief")
    conflicts = 0
    if len(trees) > 1:
        _require(args.tree and str(args.tree) == profile.get("memory_tree_path"), "merged tree required")
        merged = verify_merged_memory(args.tree, memory["sources"], trees, task="kaggle")
        plan.files.update(merged["volumes"])
        conflicts = merged["conflict_count"]
    else:
        _require(not profile.get("memory_tree_path") and args.tree == next((p for p, _ in trees.values()), None),
                 "unselected or mismatched tree")
    plan.summary = dict(mode="explicit", files=list(plan.files), sources=summaries,
                        stripped_cache_mounts=getattr(args, "_excluded_carryover_mounts", []),
                        delivery_mode=memory["delivery_mode"], delivery=delivery,
                        merged_tree=dict(enabled=bool(trees), source_count=len(trees), source_ids=list(trees),
                                         conflict_count=conflicts), warnings=warnings)
    return plan


def bind_champion(t0, delivery):
    identity = t0["identity"]
    _require(identity["sha256"] == delivery["artifact_sha"]
             and identity["entry_sha256"] == delivery["entry_sha256"], "work seed changed during capture")
    t0.update(dev_score=delivery["dev_score"], verified_lb=delivery["public_lb_score"],
              inherited_delivery=delivery, artifact_role="verified_inherited_delivery",
              delivery={"baseline": "verified_inherited_delivery", "prior_delivery": True})


def restore(args, frozen):
    """Resume only the committed decision. Never re-rank against newly visible rounds."""
    profile = args._profile
    for key in ("memory", "memory_bindings", "memory_tree_path"):
        _require(profile.get(key) == frozen.get(key), "resume selection drift")
    if not frozen.get("memory_summary"):
        raise ValueError("missing frozen memory selection")
    plan = Memory(summary=frozen["memory_summary"])
    public = Path(args.run_dir) / "public-config"
    for rel in plan.summary["files"]:
        path = public / rel
        _require(path.is_file() and not path.is_symlink(), "incomplete frozen memory")
        plan.files[rel] = path
    if args.tree:
        _require((public / "TREE.md").is_file(), "missing frozen tree")
    if args.dev_brief:
        _require((public / "DEV_BRIEF.md").is_file(), "missing frozen brief")
    for b in frozen["memory_bindings"]:
        plan.skills.extend(Path(s) for s in (b.get("skills") or []))
        for m in b.get("materials") or []:
            plan.mounts["/inputs/" + m["mount"]] = Path(m["path"])
    if frozen.get("memory_cli"):
        plan.handoff = dict(cli=frozen["memory_cli"], note="")
    return plan
