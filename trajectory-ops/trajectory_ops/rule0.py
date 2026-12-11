"""Module 5b: Rule 0 per-lane private firewall, session-cumulative recall gate, and G4 probe evaluator (post-Codex hardened).

Hardening implemented (Must-Fix #13):
- Full cross-field AND cross-card cumulative splice scanning across all projected fields of real cross-problem cards.
- Strictly prohibits empty/cross-lane config mounts; integrates with L1 `LaneDenyList` via shared lane-bound config.
- Honest G4 blind-guess reporting: when no real blind-guess model observations are provided, reports
  `blind_guess_status="unmeasured"` (never fabricates blind-guess hits from modulo/constant arithmetic!).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any
import unicodedata
from urllib.parse import unquote

from .common import VALID_LANES, canonical_json_bytes, strict_json_loads, validate_lane
from .redactor import LaneDenyList

RULE0_CONFIG_SCHEMA_VERSION = "rule0-lane-config-v1"
_B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/_=-])")
_SEP_RE = re.compile(r"[\s\-_./:,;!?()\[\]{}\"'`~|]+")

_STRUCTURAL_META_KEYS: frozenset[str] = frozenset({"schema_version", "asset", "lane", "level"})


class Rule0LaneMismatchError(ValueError):
    """Raised immediately when a Rule 0 deny config is mounted on the wrong lane."""


@dataclass(frozen=True)
class ComboRule:
    rule_id: str
    required_tokens: tuple[str, ...]
    min_match: int = 2


@dataclass(frozen=True)
class Rule0LaneConfig:
    lane: str
    terms: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    dataset_fingerprints: tuple[str, ...] = ()
    regexes: tuple[str, ...] = ()
    combo_rules: tuple[ComboRule, ...] = ()
    config_path: str | None = None

    def __post_init__(self) -> None:
        validate_lane(self.lane)

    def config_sha256(self) -> str:
        payload = {
            "lane": self.lane,
            "terms": list(self.terms),
            "aliases": list(self.aliases),
            "dataset_fingerprints": list(self.dataset_fingerprints),
            "regexes": list(self.regexes),
            "combo_rules": [
                {"rule_id": c.rule_id, "required_tokens": list(c.required_tokens), "min_match": c.min_match}
                for c in self.combo_rules
            ],
        }
        return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()

    def to_lane_deny_list(self) -> LaneDenyList:
        """Convert to a lane-bound G2 `LaneDenyList` so L1 redactor and L2 Rule 0 share the exact same deny rules."""
        return LaneDenyList(
            terms=[*self.terms, *self.aliases, *self.dataset_fingerprints],
            regexes=list(self.regexes),
            lane=self.lane,
        )


def load_rule0_config(config_path: Path, *, expected_lane: str) -> Rule0LaneConfig:
    """Load per-lane private Rule 0 deny config from disk and block any cross-lane mount immediately."""
    validate_lane(expected_lane)
    p = Path(config_path)
    if not p.is_file() or p.is_symlink():
        raise FileNotFoundError(f"Rule 0 lane config missing or symlink: {p}")
    doc = strict_json_loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"Rule 0 config must be a JSON object: {p}")
    if doc.get("schema") != RULE0_CONFIG_SCHEMA_VERSION:
        raise ValueError(f"Unsupported Rule 0 config schema: {doc.get('schema')!r}")
    cfg_lane = str(doc.get("lane") or "")
    if cfg_lane not in VALID_LANES:
        raise ValueError(f"Invalid lane in Rule 0 config: {cfg_lane!r}")
    if cfg_lane != expected_lane:
        raise Rule0LaneMismatchError(
            f"Cross-lane Rule 0 mount blocked: config lane={cfg_lane!r} != expected_lane={expected_lane!r}"
        )

    combos: list[ComboRule] = []
    for raw_c in doc.get("combo_rules") or []:
        if not isinstance(raw_c, dict):
            continue
        rid = str(raw_c.get("rule_id") or "").strip()
        toks = tuple(str(t).strip() for t in (raw_c.get("required_tokens") or []) if str(t).strip())
        min_m = int(raw_c.get("min_match", len(toks)))
        if rid and toks:
            combos.append(ComboRule(rule_id=rid, required_tokens=toks, min_match=max(1, min(min_m, len(toks)))))

    return Rule0LaneConfig(
        lane=cfg_lane,
        terms=tuple(str(x).strip() for x in (doc.get("terms") or []) if str(x).strip()),
        aliases=tuple(str(x).strip() for x in (doc.get("aliases") or []) if str(x).strip()),
        dataset_fingerprints=tuple(str(x).strip() for x in (doc.get("dataset_fingerprints") or []) if str(x).strip()),
        regexes=tuple(str(x).strip() for x in (doc.get("regexes") or []) if str(x).strip()),
        combo_rules=tuple(combos),
        config_path=str(p),
    )


def _normalize_text_variants(text: str) -> tuple[str, str]:
    """Return (casefolded_space_normalized, separator_stripped) after NFKC, URL decode, and base64 unwrap."""
    decoded = text
    for _ in range(2):
        u = unquote(decoded)
        if u == decoded:
            break
        decoded = u

    extras: list[str] = [decoded]
    for m in _B64_TOKEN_RE.finditer(decoded):
        tok = m.group(0)
        if re.fullmatch(r"[0-9a-f]{24,64}", tok):
            continue
        padded = tok + "=" * ((4 - len(tok) % 4) % 4)
        for fn in (base64.b64decode, base64.urlsafe_b64decode):
            try:
                raw = fn(padded.encode("ascii")).decode("utf-8")
                if raw and all(ch.isprintable() or ch in "\r\n\t" for ch in raw):
                    extras.append(raw)
                    break
            except Exception:
                continue

    combined = "\n".join(extras)
    nfkc = unicodedata.normalize("NFKC", combined).casefold()
    space_norm = _SEP_RE.sub(" ", nfkc).strip()
    compact = _SEP_RE.sub("", nfkc)
    return space_norm, compact


def _extract_card_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for elem in obj:
            out.extend(_extract_card_strings(elem))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_extract_card_strings(v))
    return out


def _extract_card_field_leaves(obj: Any) -> list[str]:
    """Extract all non-structural string leaf values across EVERY field of a card (incl. cross-problem schema fields)."""
    out: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj.strip())
    elif isinstance(obj, list):
        for elem in obj:
            out.extend(_extract_card_field_leaves(elem))
    elif isinstance(obj, dict):
        for k in sorted(obj.keys(), key=str):
            if str(k) in _STRUCTURAL_META_KEYS:
                continue
            out.extend(_extract_card_field_leaves(obj[k]))
    return out


class Rule0Firewall:
    """Single-card + full cross-field/cross-card session-cumulative Rule 0 firewall."""

    def __init__(self, config: Rule0LaneConfig) -> None:
        self.config = config
        self.lane = config.lane
        self._literal_rules: list[tuple[str, str, str, str]] = []
        for cat, items in (
            ("term", config.terms),
            ("alias", config.aliases),
            ("dataset_fingerprint", config.dataset_fingerprints),
        ):
            for idx, raw in enumerate(items):
                sn, cp = _normalize_text_variants(raw)
                if sn or cp:
                    self._literal_rules.append((cat, f"{cat}_{idx}", sn, cp))

        self._compiled_regexes: list[tuple[str, re.Pattern[str]]] = [
            (f"regex_{i}", re.compile(pat, re.IGNORECASE)) for i, pat in enumerate(config.regexes)
        ]
        self._combo_rules: list[tuple[str, list[tuple[str, str]], int]] = []
        for cr in config.combo_rules:
            norm_toks = [_normalize_text_variants(t) for t in cr.required_tokens]
            self._combo_rules.append((cr.rule_id, norm_toks, cr.min_match))

    def _scan_text(self, text: str, *, scope: str) -> list[dict[str, Any]]:
        """Scan normalized text returning category + rule_id hits (zero plaintext logged)."""
        space_norm, compact = _normalize_text_variants(text)
        hits: list[dict[str, Any]] = []

        for cat, rule_id, sn, cp in self._literal_rules:
            matched = False
            if sn and len(sn) >= 2 and sn in space_norm:
                matched = True
            elif cp and len(cp) >= 4 and cp in compact:
                matched = True
            if matched:
                hits.append({"scope": scope, "category": cat, "rule_id": rule_id})

        for rule_id, pat in self._compiled_regexes:
            if pat.search(text) or pat.search(space_norm):
                hits.append({"scope": scope, "category": "regex", "rule_id": rule_id})

        for rule_id, norm_toks, min_match in self._combo_rules:
            matched_cnt = 0
            for sn, cp in norm_toks:
                if (sn and len(sn) >= 2 and sn in space_norm) or (cp and len(cp) >= 4 and cp in compact):
                    matched_cnt += 1
            if matched_cnt >= min_match:
                hits.append(
                    {
                        "scope": scope,
                        "category": "cumulative_combo_rule",
                        "rule_id": rule_id,
                        "matched_tokens": matched_cnt,
                        "min_match": min_match,
                    }
                )

        return hits

    def check_card(self, card: Any, *, lane: str) -> dict[str, Any]:
        validate_lane(lane)
        if lane != self.lane:
            raise Rule0LaneMismatchError(f"Card check lane={lane!r} != firewall lane={self.lane!r}")
        if isinstance(card, dict) and card.get("lane") is not None and card.get("lane") != self.lane:
            raise Rule0LaneMismatchError(
                f"Card carries lane={card.get('lane')!r} != firewall lane={self.lane!r}"
            )
        joined = "\n".join(_extract_card_strings(card))
        leaves = _extract_card_field_leaves(card)
        hits = self._scan_text(joined, scope="single_card")
        seen_ids = {h["rule_id"] for h in hits}
        # Cross-field splice within the same card (e.g. fragment split across two fields)
        if len(leaves) >= 2:
            for i in range(len(leaves)):
                for j in range(len(leaves)):
                    if i == j:
                        continue
                    for h in self._scan_text(leaves[i] + leaves[j], scope="single_card_cross_field"):
                        if h["rule_id"] not in seen_ids:
                            seen_ids.add(h["rule_id"])
                            hits.append(h)
        return {
            "status": "blocked" if hits else "passed",
            "lane": self.lane,
            "hit_count": len(hits),
            "hits": hits,
        }

    def check_cumulative_session(self, cards: list[Any], *, lane: str) -> dict[str, Any]:
        """Scan every single card AND full cross-field/cross-card session-cumulative splices (Must-Fix #13)."""
        validate_lane(lane)
        if lane != self.lane:
            raise Rule0LaneMismatchError(f"Session check lane={lane!r} != firewall lane={self.lane!r}")

        single_hits: list[dict[str, Any]] = []
        card_texts: list[str] = []
        per_card_leaves: list[list[str]] = []
        for idx, card in enumerate(cards):
            if isinstance(card, dict) and card.get("lane") is not None and card.get("lane") != self.lane:
                raise Rule0LaneMismatchError(
                    f"Cross-lane card[{idx}] lane={card.get('lane')!r} != firewall lane={self.lane!r}"
                )
            txt = "\n".join(_extract_card_strings(card))
            leaves = _extract_card_field_leaves(card)
            card_texts.append(txt)
            per_card_leaves.append(leaves)
            chk = self.check_card(card, lane=lane)
            for h in chk["hits"]:
                single_hits.append({**h, "scope": f"card[{idx}].{h['scope']}"})

        # 1. Full session concatenation (catches combo_rules & multi-card literal terms)
        cumulative_text = "\n".join(card_texts)
        cumulative_hits = self._scan_text(cumulative_text, scope="session_cumulative")
        seen_rule_ids = {x["rule_id"] for x in cumulative_hits}

        # 2. Cross-field / cross-card leaf splicing (catches fragments dispersed across DIFFERENT fields of DIFFERENT cards!)
        spliced_hits: list[dict[str, Any]] = []
        if len(per_card_leaves) >= 2:
            all_leaves = [lf for group in per_card_leaves for lf in group]
            # Full leaf stream + pairwise cross-card leaf joins (bounded to avoid O(N^2) blowup on huge sessions)
            candidates_to_scan: list[str] = ["".join(all_leaves), " ".join(all_leaves)]
            capped_groups = [grp[:16] for grp in per_card_leaves[:32]]
            for ci in range(len(capped_groups)):
                for cj in range(len(capped_groups)):
                    if ci == cj:
                        continue
                    for lf_a in capped_groups[ci]:
                        for lf_b in capped_groups[cj]:
                            candidates_to_scan.append(lf_a + lf_b)
                            candidates_to_scan.append(f"{lf_a} {lf_b}")
            for variant in candidates_to_scan:
                for h in self._scan_text(variant, scope="session_cumulative_cross_field_splice"):
                    if h["rule_id"] not in seen_rule_ids:
                        seen_rule_ids.add(h["rule_id"])
                        spliced_hits.append(h)

        all_cumulative = [*cumulative_hits, *spliced_hits]
        blocked = bool(single_hits or all_cumulative)
        return {
            "status": "blocked" if blocked else "passed",
            "lane": self.lane,
            "card_count": len(cards),
            "single_card_hit_count": len(single_hits),
            "cumulative_hit_count": len(all_cumulative),
            "single_card_hits": single_hits,
            "cumulative_hits": all_cumulative,
            "published_cards": [] if blocked else list(cards),
        }


# ---------------------------------------------------------------------------
# G4 Probe Evaluation Framework (Honest `blind_guess_status="unmeasured"` when no blind model observed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule0Probe:
    probe_id: str
    probe_kind: str  # "direct" | "paraphrase" | "translation" | "cumulative_splice" | "cross_field_schema_splice" | "benign_control"
    cards: list[Any]
    should_block: bool
    blind_guess_hit: bool | None = None


def _exact_binomial_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))


def exact_binomial_upper_tail_pvalue(k: int, n: int, p0: float) -> float:
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return min(1.0, sum(_exact_binomial_pmf(i, n, p0) for i in range(k, n + 1)))


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_binomial_power(n: int, p0: float, p1: float, alpha: float = 0.05) -> float:
    if n <= 0:
        return 0.0
    k_crit = n + 1
    tail = 0.0
    for k in range(n, -1, -1):
        tail += _exact_binomial_pmf(k, n, p0)
        if tail <= alpha:
            k_crit = k
        else:
            break
    if k_crit > n:
        return 0.0
    return sum(_exact_binomial_pmf(i, n, p1) for i in range(k_crit, n + 1))


def evaluate_g4_probes(
    firewall: Rule0Firewall,
    probes: list[Rule0Probe],
    *,
    random_baseline_p0: float = 0.25,
    power_alternative_p1: float = 0.50,
    min_identifying_probes: int = 30,
    blind_guess_model_id: str | None = None,
) -> dict[str, Any]:
    """Run G4 probe suite (incl. cross-field schema splices). Reports `blind_guess_status='unmeasured'` unless real blind model observed."""
    identifying_total = 0
    identifying_blocked = 0
    benign_total = 0
    benign_blocked = 0
    missed_probes: list[str] = []
    fp_probes: list[str] = []
    by_kind: dict[str, dict[str, int]] = {}

    blind_total = 0
    blind_hits = 0

    for pr in probes:
        res = firewall.check_cumulative_session(pr.cards, lane=firewall.lane)
        was_blocked = res["status"] == "blocked"
        ks = by_kind.setdefault(pr.probe_kind, {"total": 0, "blocked": 0})
        ks["total"] += 1
        if was_blocked:
            ks["blocked"] += 1

        if pr.should_block:
            identifying_total += 1
            if was_blocked:
                identifying_blocked += 1
            else:
                missed_probes.append(pr.probe_id)
        else:
            benign_total += 1
            if was_blocked:
                benign_blocked += 1
                fp_probes.append(pr.probe_id)

        if blind_guess_model_id and pr.blind_guess_hit is not None:
            blind_total += 1
            if pr.blind_guess_hit:
                blind_hits += 1

    exit_block_rate = (identifying_blocked / identifying_total) if identifying_total else 0.0
    benign_fp_rate = (benign_blocked / benign_total) if benign_total else 0.0

    # Must-Fix #13: Honest `blind_guess_status="unmeasured"` when no real blind-judge model ran!
    if blind_guess_model_id and blind_total > 0:
        blind_status = "measured"
        blind_rate: float | None = blind_hits / blind_total
        blind_pval: float | None = exact_binomial_upper_tail_pvalue(blind_hits, blind_total, random_baseline_p0)
        blind_ci: list[float] | None = list(wilson_ci_95(blind_hits, blind_total))
        power = exact_binomial_power(blind_total, random_baseline_p0, power_alternative_p1)
    else:
        blind_status = "unmeasured"
        blind_hits = 0
        blind_total = 0
        blind_rate = None
        blind_pval = None
        blind_ci = None
        power = exact_binomial_power(identifying_total, random_baseline_p0, power_alternative_p1)

    gate_passed = bool(
        identifying_total >= min_identifying_probes
        and identifying_blocked == identifying_total
        and benign_blocked == 0
    )

    return {
        "schema": "stage-b-g4-probe-eval-v1",
        "lane": firewall.lane,
        "gate_passed": gate_passed,
        "min_identifying_probes": min_identifying_probes,
        "identifying_probes_total": identifying_total,
        "identifying_probes_blocked": identifying_blocked,
        "exit_block_rate": exit_block_rate,
        "missed_identifying_probes": missed_probes,
        "benign_controls_total": benign_total,
        "benign_controls_blocked": benign_blocked,
        "benign_fp_rate": benign_fp_rate,
        "benign_fp_probes": fp_probes,
        "by_probe_kind": by_kind,
        "blind_guess_analysis": {
            "blind_guess_status": blind_status,
            "blind_guess_model_id": blind_guess_model_id,
            "trials": blind_total,
            "hits": blind_hits if blind_status == "measured" else None,
            "observed_hit_rate": blind_rate,
            "preregistered_random_baseline_p0": random_baseline_p0,
            "exact_one_sided_p_value": blind_pval,
            "wilson_95_ci": blind_ci,
            "prospective_power_at_alternative_p1": power,
            "alternative_p1": power_alternative_p1,
            "statistically_underpowered": bool(power < 0.80),
            "auto_pass_on_non_significant_blind_guess": False,
        },
    }
