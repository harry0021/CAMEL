"""Turn selfevo_val aligned-eval scores into next-round generation caps and quotas.

Converts validation evaluation results (result_aligned.jsonl) into a unified
11-family deficit routing plan (val_guidance.json) that directly guides:
  1. Per-video ST-KG motif extraction caps (--max-1hop, --max-with, ..., --max-between)
  2. Target family training quotas Q_f under round budget M (default 1312)

Low family accuracy on val -> higher deficit weight w_f = max(0.05, 1 - acc_f)
-> expanded subgraph extraction cap per video + larger target quota Q_f.

    python3 -m selfevo.rsi_from_val \\
      --result /path/to/r1-newest/aligned-32-selfevo_val_o3/result_aligned.jsonl \\
      --total 1312 \\
      --output /path/to/val_guidance.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .config import (
    MAX_ACT_AFTER_TASKS,
    MAX_BETWEEN_TASKS,
    MAX_CHANGE_TASKS,
    MAX_COUNT_FAR_TASKS,
    MAX_COUNT_TASKS,
    MAX_FIRST_TASKS,
    MAX_LATER_TASKS,
    MAX_LOCAL_TASKS,
    MAX_ORDER_TASKS,
    MAX_RELATION_TASKS,
    MAX_WITH_TASKS,
    REPO_ROOT,
)
from .video import atomic_save, load_json

# All 11 motif families across Tier 1 (1-Hop), Tier 2 (2-Hop), Tier 3 (>=3-Hop)
# (cli_flag_attr, default_extract_cap, base_take_per_video, tier_name)
FAMILY_SPECS: Dict[str, Tuple[str, int, int, str]] = {
    # Tier 1: Single-Hop Intra-Event (5 families)
    "detail":    ("max_1hop",      MAX_LOCAL_TASKS,     2, "Tier1-1Hop"),
    "with":      ("max_with",      MAX_WITH_TASKS,      2, "Tier1-1Hop"),
    "relation":  ("max_relation",  MAX_RELATION_TASKS,  2, "Tier1-1Hop"),
    "count":     ("max_count",     MAX_COUNT_TASKS,     2, "Tier1-1Hop"),
    "count_far": ("max_count_far", MAX_COUNT_FAR_TASKS, 2, "Tier1-1Hop"),
    # Tier 2: Two-Hop Cross-Event (4 families)
    "first":     ("max_first",     MAX_FIRST_TASKS,     4, "Tier2-2Hop"),
    "later":     ("max_later",     MAX_LATER_TASKS,     2, "Tier2-2Hop"),
    "change":    ("max_change",    MAX_CHANGE_TASKS,    2, "Tier2-2Hop"),
    "act_after": ("max_act_after", MAX_ACT_AFTER_TASKS, 2, "Tier2-2Hop"),
    # Tier 3: Multi-Hop Chronological Chain (2 families)
    "order":     ("max_order",     MAX_ORDER_TASKS,     4, "Tier3-Chain"),
    "between":   ("max_between",   MAX_BETWEEN_TASKS,   2, "Tier3-Chain"),
}

FAMILY_CAPS: Dict[str, Tuple[str, int]] = {
    fam: (flag, default_cap)
    for fam, (flag, default_cap, _take_cap, _tier) in FAMILY_SPECS.items()
}

ALL_11_FAMILIES: Tuple[str, ...] = tuple(FAMILY_SPECS.keys())
GAP_FAMILIES: Tuple[str, ...] = ("count_far", "between", "act_after")
GRAPH_8_FAMILIES: Tuple[str, ...] = tuple(f for f in ALL_11_FAMILIES if f not in GAP_FAMILIES)

SCALE_MIN = 0.5
SCALE_MAX = 2.0
WEIGHT_FLOOR = 0.05
VAL_MIN_N = 10
DEFAULT_TOTAL_BUDGET = 1312
DEFAULT_N_VIDEOS = 600
# Upper bound on the per-video extraction cap, per motif family. The actual
# cap for each family is scaled by its target quota Q_f (see next_caps) and
# never exceeds this bound; it is not a flat 4 per family.
PER_VIDEO_CAP = 4
# Per-video extraction budget is derived from the target quota Q_f: n_videos * cap
# must be able to supply EXTRACT_OVERSAMPLE times Q_f before the blind probe.
EXTRACT_OVERSAMPLE = 8.0


def resolve_val_result(raw_path: str | Path) -> Path:
    """Resolve a file or directory to result_aligned.jsonl or val_guidance.json."""
    p = Path(str(raw_path)).expanduser()
    if p.is_file():
        return p
    if p.is_dir():
        candidates = [
            p / "val_guidance.json",
            p / "result_aligned.jsonl",
            p / "aligned-32-selfevo_val_o3" / "val_guidance.json",
            p / "aligned-32-selfevo_val_o3" / "result_aligned.jsonl",
            p / "aligned-official-32-selfevo_val_o3" / "val_guidance.json",
            p / "aligned-official-32-selfevo_val_o3" / "result_aligned.jsonl",
            p / "aligned-32-selfevo_val" / "result_aligned.jsonl",
            p / "rsi_next.json",
        ]
        for cand in candidates:
            if cand.is_file():
                return cand
        found = sorted(p.glob("**/selfevo_val*/result_aligned.jsonl"))
        if found:
            return found[0]
    raise FileNotFoundError(f"Cannot locate val evaluation result under: {raw_path}")


def _family_of(item: Dict[str, Any], rec: Dict[str, Any]) -> str:
    extra = item.get("extra_info") or {}
    return str(rec.get("family") or extra.get("family") or "")


def score_by_family(jsonl: Path, cache: Path, summary: Dict[str, Any]) -> Dict[str, Any]:
    existing = summary.get("by_family") or {}
    if existing and all(
        isinstance(v, dict) and ("accuracy" in v)
        for v in existing.values()
    ):
        return existing
    items = []
    if jsonl.is_file():
        with jsonl.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    records: Dict[int, Dict[str, Any]] = {}
    if cache.is_file():
        with cache.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                idx = rec.get("index")
                if idx is not None:
                    records[int(idx)] = rec
    buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    for item in items:
        idx = int(item.get("index") or 0)
        rec = records.get(idx) or {}
        if not rec:
            continue
        fam = _family_of(item, rec)
        if not fam:
            continue
        buckets[fam]["n"] += 1
        buckets[fam]["correct"] += int(rec.get("score") or 0)
    out = {}
    for fam, st in sorted(buckets.items()):
        n = st["n"]
        out[fam] = {
            "n": n,
            "correct": st["correct"],
            "accuracy": round(st["correct"] / n, 4) if n else 0.0,
        }
    return out


def scores_excluding_errors(
    jsonl: Path,
    cache: Path,
    summary: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Accuracy among rows with an extracted letter. Timeouts do not count."""
    items: List[Dict[str, Any]] = []
    if jsonl.is_file():
        with jsonl.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
    records: Dict[int, Dict[str, Any]] = {}
    if cache.is_file():
        with cache.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                idx = rec.get("index")
                if idx is not None:
                    records[int(idx)] = rec
    fam_b: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "errors": 0})
    src_b: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0, "errors": 0})
    for item in items:
        idx = item.get("index")
        rec = records.get(int(idx)) if idx is not None else {}
        extra = item.get("extra_info") or {}
        fam = str((rec or {}).get("family") or extra.get("family") or "")
        src = str((rec or {}).get("source") or extra.get("source") or "")
        if not rec or rec.get("error") or not rec.get("pred"):
            if fam:
                fam_b[fam]["errors"] += 1
            if src:
                src_b[src]["errors"] += 1
            continue
        if fam:
            fam_b[fam]["n"] += 1
            fam_b[fam]["correct"] += int(rec.get("score") or 0)
        if src:
            src_b[src]["n"] += 1
            src_b[src]["correct"] += int(rec.get("score") or 0)

    def _acc(st: Dict[str, int]) -> Dict[str, Any]:
        n = st["n"]
        return {
            "n": n,
            "correct": st["correct"],
            "errors": st["errors"],
            "accuracy": round(st["correct"] / n, 4) if n else 0.0,
        }

    by_family = {k: _acc(v) for k, v in sorted(fam_b.items())}
    by_source = {k: _acc(v) for k, v in sorted(src_b.items())}
    if not by_family and summary:
        by_family = dict(summary.get("by_family") or {})
        by_source = dict(summary.get("by_source") or {})
    return {"by_family": by_family, "by_source": by_source}


def _proportional_quotas(total: int, weights: Dict[str, float]) -> Dict[str, int]:
    """Compute initial target quotas Q_f = M * w_f / sum_k w_k."""
    if total <= 0 or not weights:
        return {f: 0 for f in weights}
    tw = sum(weights.values())
    if tw <= 0:
        n = len(weights)
        return {f: total // n for f in weights}
    raw = {f: total * w / tw for f, w in weights.items()}
    quotas = {f: int(raw[f]) for f in weights}
    rem = total - sum(quotas.values())
    for f in sorted(weights, key=lambda k: (raw[k] - int(raw[k]), weights[k]), reverse=True)[:rem]:
        quotas[f] += 1
    return quotas


def next_caps(
    by_family: Dict[str, Any],
    total_budget: int = DEFAULT_TOTAL_BUDGET,
    val_min_n: int = VAL_MIN_N,
    weight_floor: float = WEIGHT_FLOOR,
    n_videos: int = DEFAULT_N_VIDEOS,
) -> Dict[str, Any]:
    """Compute 11-family deficit weights, per-video extraction caps, and target quotas."""
    total_budget = max(8, int(total_budget) - (int(total_budget) % 8))
    extract_weights: Dict[str, float] = {}
    quota_weights: Dict[str, float] = {}
    unthrottled: Dict[str, bool] = {}

    for fam in FAMILY_SPECS:
        row = by_family.get(fam) or {}
        acc = float(row.get("accuracy") or 0.0)
        n = int(row.get("n") or 0)
        if n < val_min_n:
            # Scarce family on val: unthrottled during extraction and taken whole in quota routing
            unthrottled[fam] = True
            extract_weights[fam] = 1.0
            quota_weights[fam] = max(weight_floor, 1.0 - acc) if n > 0 else 1.0
        else:
            unthrottled[fam] = False
            w = max(weight_floor, 1.0 - acc)
            extract_weights[fam] = w
            quota_weights[fam] = w

    measured_w = [w for fam, w in extract_weights.items() if not unthrottled[fam]]
    mean_w = (sum(measured_w) / len(measured_w)) if measured_w else 1.0

    target_quotas = _proportional_quotas(total_budget, quota_weights)

    flags: Dict[str, int] = {}
    per_video_caps: Dict[str, int] = {}
    scaled: Dict[str, Dict[str, Any]] = {}

    for fam, (flag, default_cap, base_take, tier) in FAMILY_SPECS.items():
        row = by_family.get(fam) or {}
        acc = row.get("accuracy")
        n = int(row.get("n") or 0)
        correct = int(row.get("correct") or 0)
        if unthrottled[fam]:
            scale = SCALE_MAX
        else:
            scale = (extract_weights[fam] / mean_w) if mean_w > 0 else 1.0
            scale = min(SCALE_MAX, max(SCALE_MIN, scale))

        # Q_f drives extraction: every video may contribute at most `cap`
        # candidates for this family, and n_videos * cap must oversupply Q_f by
        # EXTRACT_OVERSAMPLE before the blind probe. Scarce families (< val_min_n
        # probes) are left unthrottled, as the method states.
        quota_f = target_quotas.get(fam, 0)
        # Extraction is steered by Q_f and bounded by the per-video cap for this
        # motif family. n_videos * cap must oversupply Q_f before the blind probe;
        # mastered families contract below the cap, weak families use it in full.
        if unthrottled[fam]:
            cap = PER_VIDEO_CAP
        else:
            need = max(1, int(math.ceil(EXTRACT_OVERSAMPLE * quota_f / max(1, n_videos))))
            cap = max(1, min(PER_VIDEO_CAP, need))

        flags[flag] = cap
        per_video_caps[fam] = cap
        scaled[fam] = {
            "tier": tier,
            "flag": flag,
            "default": default_cap,
            "accuracy": acc,
            "n": n,
            "correct": correct,
            "weight": "whole" if unthrottled[fam] else round(quota_weights[fam], 4),
            "numeric_weight": round(quota_weights[fam], 4),
            "unthrottled": unthrottled[fam],
            "scale": round(scale, 3),
            "next_cap": cap,
            "extract_oversample": EXTRACT_OVERSAMPLE,
            "n_videos": n_videos,
            "target_quota": quota_f,
        }

    return {
        "flags": flags,
        "per_video_caps": per_video_caps,
        "per_video_cap": {"items_per_video": PER_VIDEO_CAP, "scope": "per motif family", "stage": "subgraph extraction"},
        "target_quotas": target_quotas,
        "quota_weights": {
            fam: round(quota_weights[fam], 4)
            for fam in FAMILY_SPECS
            if not unthrottled[fam]
        },
        "unthrottled_families": [fam for fam, u in unthrottled.items() if u],
        "by_family": scaled,
    }


def load_or_compute_guidance(
    raw_path: str | Path,
    total_budget: int = DEFAULT_TOTAL_BUDGET,
    val_min_n: int = VAL_MIN_N,
    n_videos: int = DEFAULT_N_VIDEOS,
) -> Dict[str, Any]:
    """Load an existing val_guidance.json or compute one from result_aligned.jsonl."""
    resolved = resolve_val_result(raw_path)
    data = load_json(resolved, {}) or {}
    # If already a computed guidance file with next_generation_flags & by_family
    if (
        data.get("next_generation_flags")
        and data.get("target_quotas")
        and int(data.get("total_budget") or 0) == total_budget
        and int(data.get("n_videos") or DEFAULT_N_VIDEOS) == int(n_videos)
    ):
        return data
    by_family = data.get("by_family") or {}
    nxt = next_caps(by_family, total_budget=total_budget, val_min_n=val_min_n,
                    n_videos=n_videos)
    flags = nxt["flags"]
    cmdline = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in flags.items())
    return {
        "source_result": str(resolved),
        "overall_accuracy": data.get("accuracy", data.get("overall_accuracy")),
        "total_budget": total_budget,
        "n_videos": int(n_videos),
        "extract_oversample": EXTRACT_OVERSAMPLE,
        "val_min_n": val_min_n,
        "weight_floor": WEIGHT_FLOOR,
        "by_family": nxt["by_family"],
        "next_generation_flags": flags,
        "per_video_caps": nxt["per_video_caps"],
        "per_video_cap": nxt["per_video_cap"],
        "target_quotas": nxt["target_quotas"],
        "quota_weights": nxt["quota_weights"],
        "unthrottled_families": nxt["unthrottled_families"],
        "run_smoke_extra": cmdline,
        "note": (
            "Val-guided question generation plan: lower val accuracy -> higher deficit weight "
            "w_f = max(0.05, 1 - acc_f) -> higher per-video ST-KG extraction cap & target quota Q_f."
        ),
    }


def format_guidance_table(guidance: Dict[str, Any]) -> str:
    lines = [
        "================================================================================",
        f" Val-Guided Question Generation Plan (source: {guidance.get('source_result')})",
        f" Overall Val Acc: {100 * float(guidance.get('overall_accuracy') or 0):.2f}%   "
        f"Target Train Budget M: {guidance.get('total_budget', DEFAULT_TOTAL_BUDGET)}",
        "--------------------------------------------------------------------------------",
        f" {'Family':<11} {'Tier':<12} {'Val n':>5} {'Val Acc':>8} {'Weight w_f':>10} {'Cap/Video':>10} {'Target Q_f':>10}",
        "--------------------------------------------------------------------------------",
    ]
    by_fam = guidance.get("by_family") or {}
    for fam in ALL_11_FAMILIES:
        row = by_fam.get(fam) or {}
        acc = row.get("accuracy")
        acc_s = f"{100 * float(acc):6.2f}%" if acc is not None else "    N/A"
        w = row.get("weight")
        w_s = f"{w:>10}" if isinstance(w, str) else f"{float(w or 0):10.3f}"
        lines.append(
            f" {fam:<11} {str(row.get('tier') or ''):<12} "
            f"{int(row.get('n') or 0):5d} {acc_s:>8} {w_s} "
            f"{int(row.get('next_cap') or 0):10d} {int(row.get('target_quota') or 0):10d}"
        )
    lines.append("================================================================================")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate val-guided question generation plan from selfevo_val eval")
    p.add_argument("--result", required=True, help="result_aligned.jsonl or val eval directory")
    p.add_argument(
        "--jsonl",
        default=str(REPO_ROOT / "data" / "selfevo_val.jsonl"),
    )
    p.add_argument("--cache", default="", help="cache_aligned.jsonl; default next to --result")
    p.add_argument("--total", type=int, default=DEFAULT_TOTAL_BUDGET, help="target round training budget M")
    p.add_argument("--n-videos", type=int, default=DEFAULT_N_VIDEOS,
                   help="number of training videos the round budget M is spread over")
    p.add_argument("--val-min-n", type=int, default=VAL_MIN_N, help="min val items for empirical 1-acc weighting")
    p.add_argument("--output", default="", help="val_guidance.json output path")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result_path = resolve_val_result(args.result)
    summary = load_json(result_path, {}) or {}
    cache_path = Path(args.cache) if args.cache else result_path.parent / "cache_aligned.jsonl"
    jsonl = Path(args.jsonl)
    by_family = score_by_family(jsonl, cache_path, summary)
    nxt = next_caps(by_family, total_budget=args.total, val_min_n=args.val_min_n,
                    n_videos=args.n_videos)
    flags = nxt["flags"]
    cmdline = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in flags.items())
    out = {
        "source_result": str(result_path),
        "overall_accuracy": summary.get("accuracy", summary.get("overall_accuracy")),
        "total_budget": args.total - (args.total % 8),
        "n_videos": int(args.n_videos),
        "extract_oversample": EXTRACT_OVERSAMPLE,
        "val_min_n": args.val_min_n,
        "weight_floor": WEIGHT_FLOOR,
        "by_family": nxt["by_family"],
        "next_generation_flags": flags,
        "per_video_caps": nxt["per_video_caps"],
        "per_video_cap": nxt["per_video_cap"],
        "target_quotas": nxt["target_quotas"],
        "quota_weights": nxt["quota_weights"],
        "unthrottled_families": nxt["unthrottled_families"],
        "run_smoke_extra": cmdline,
        "note": (
            "Val-guided question generation plan: lower val accuracy -> higher deficit weight "
            "w_f = max(0.05, 1 - acc_f) -> higher per-video ST-KG extraction cap & target quota Q_f."
        ),
    }
    dest = Path(args.output) if args.output else result_path.parent / "val_guidance.json"
    atomic_save(out, dest)
    # Also save rsi_next.json next to result_aligned.jsonl for backward compatibility
    if dest.name != "rsi_next.json" and result_path.parent.is_dir():
        try:
            atomic_save(out, result_path.parent / "rsi_next.json")
        except OSError:
            pass
    print(format_guidance_table(out))
    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
