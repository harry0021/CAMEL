"""Val-guided VL-8B train set synthesis on the caller-supplied training clips.

Guided by the validation evaluation profile (result_aligned.jsonl or val_guidance.json):
1. Computes each motif family's deficit priority weight w_f = max(0.05, 1 - acc_f)
   and target acquisition quota Q_f under round budget M (default 1312, aligned to 8).
2. Queries the val-guided ST-KG motif pools (8 core graph families + 3 multi-hop
   gap families count_far / between / act_after verified by the 3-rollout 0-frame
   blind probe), enforcing per-video caps scaled by each family's target
   quota Q_f and bounded above by 4 items per motif family.
3. If a scarce family has fewer than VAL_MIN_N validation probes or fewer valid
   graph instances than its target quota Q_f, all valid instances are retained
   and the residual budget is redistributed proportionally by w_f across the
   remaining families.
4. Balances option letters A-D within each family, shuffles, and exports
   train.parquet / val.parquet / selected.jsonl / manifest.json for VERL GRPO.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import PIPELINE_VERSION, REPO_ROOT
from .export_o3_val import (
    LETTERS,
    SHUFFLE_SEED,
    VL8B_THINK_INSTRUCTION,
    WEAK_FAMS,
    _new_rows,
    _old_rows,
    _uids,
    letter_of,
    prepare_export_items,
    to_verl_row,
)
from .rsi_from_val import resolve_val_result
from .video import atomic_save

# Upper bound on items per video per motif family. Extraction itself uses
# Q_f-scaled caps from rsi_from_val (at most this bound); the compiler
# re-applies the same upper bound while instantiating.
PER_VIDEO_CAP = 4
VAL_MIN_N = 10
WEIGHT_FLOOR = 0.05
DEFAULT_TOTAL = 1312


def _take(rows: List[Dict[str, Any]], target: int, per_video: int) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["video_uid"])].append(row)
    for group in grouped.values():
        group.sort(key=lambda r: r.get("_key") or "")
        del group[per_video:]
    got: List[Dict[str, Any]] = []
    while len(got) < target and any(grouped.values()):
        progressed = False
        for uid in sorted(grouped):
            if len(got) >= target:
                break
            if grouped[uid]:
                got.append(grouped[uid].pop(0))
                progressed = True
        if not progressed:
            break
    return got


def _snap(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    extra = len(items) % 8
    if extra == 0:
        return items
    drop_ids = set()
    for fam in ("count_far", "act_after", "between"):
        group = [r for r in items if r.get("family") == fam and id(r) not in drop_ids]
        group.sort(key=lambda r: r.get("_key") or "")
        for row in group:
            if len(drop_ids) >= extra:
                break
            drop_ids.add(id(row))
        if len(drop_ids) >= extra:
            break
    return [r for r in items if id(r) not in drop_ids]


def _shares(total: int, avail: Dict[str, int], weights: Dict[str, float]) -> Dict[str, int]:
    whole = {f for f in avail if f not in weights}
    got = {f: avail[f] for f in whole}
    left = total - sum(got.values())
    open_fams = [f for f in avail if f not in whole]
    while open_fams and left > 0:
        tw = sum(weights[f] for f in open_fams)
        full = [f for f in open_fams if avail[f] <= left * weights[f] / tw]
        if not full:
            break
        for f in full:
            got[f] = avail[f]
            left -= avail[f]
            open_fams.remove(f)
    if open_fams and left > 0:
        tw = sum(weights[f] for f in open_fams)
        raw = {f: left * weights[f] / tw for f in open_fams}
        for f in open_fams:
            got[f] = int(raw[f])
        rem = left - sum(got[f] for f in open_fams)
        for f in sorted(open_fams, key=lambda f: raw[f] - int(raw[f]), reverse=True)[:rem]:
            got[f] += 1
    for f in open_fams:
        got.setdefault(f, 0)
    return got


def summarize(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    weak = sum(1 for r in items if r.get("family") in WEAK_FAMS)
    by_fam = Counter(r.get("family") for r in items)
    by_src = Counter(r.get("source") for r in items)
    by_src_fam = Counter((r.get("source"), r.get("family")) for r in items)
    by_let = Counter((r.get("letter") or letter_of(r) or "") for r in items)
    by_fam_let = Counter((r.get("family"), r.get("letter") or letter_of(r) or "") for r in items)
    n_vid = len({(r["source"], r["video_uid"]) for r in items})
    return {
        "n": n,
        "n_videos": n_vid,
        "n_weak": weak,
        "weak_frac": round(weak / n, 4) if n else 0.0,
        "by_family": dict(by_fam),
        "by_source": dict(by_src),
        "by_letter": {k: by_let[k] for k in LETTERS if by_let[k]},
        "by_source_family": {f"{src}:{fam}": c for (src, fam), c in sorted(by_src_fam.items())},
        "by_family_letter": {f"{fam}:{let}": c for (fam, let), c in sorted(by_fam_let.items())},
    }


def pick_val(items: Sequence[Dict[str, Any]], n_val: int = 64) -> List[Dict[str, Any]]:
    if n_val <= 0 or not items:
        return []
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_fam[str(item.get("family") or "")].append(item)
    for rows in by_fam.values():
        rows.sort(key=lambda r: r["_key"])
    val: List[Dict[str, Any]] = []
    seen = set()
    fams = sorted(by_fam)
    i = 0
    while len(val) < n_val and fams:
        fam = fams[i % len(fams)]
        rows = by_fam[fam]
        slot = i // len(fams)
        i += 1
        if slot >= len(rows):
            if all(i // len(fams) >= len(by_fam[f]) for f in fams):
                break
            continue
        item = rows[slot]
        key = (item["source"], item["video_uid"], item.get("tid") or "")
        if key in seen:
            continue
        seen.add(key)
        val.append(item)
    return val


def write_parquet(rows: List[Dict[str, Any]], path: Path) -> None:
    from datasets import Dataset
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(rows).to_parquet(str(path))


def _write_export(
    selected: List[Dict[str, Any]],
    pool_n: int,
    out: Path,
    n_val: int,
    extra_report: Dict[str, Any],
    *,
    shuffle: bool = True,
    rebalance: bool = True,
    seed: str = SHUFFLE_SEED,
    instruction: str = VL8B_THINK_INSTRUCTION,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    selected = prepare_export_items(selected, rebalance=rebalance, shuffle=shuffle, seed=seed)
    extra_report = {
        **extra_report,
        "shuffled": shuffle,
        "rebalanced_letters": rebalance,
        "shuffle_seed": seed if shuffle else "",
    }
    train_rows = [to_verl_row(item, i, "train", instruction) for i, item in enumerate(selected)]
    val_items = pick_val(selected, n_val)
    val_rows = [to_verl_row(item, i, "val", instruction) for i, item in enumerate(val_items)]
    write_parquet(train_rows, out / "train.parquet")
    if val_rows:
        write_parquet(val_rows, out / "val.parquet")
    slim = [
        {
            "source": item["source"],
            "video_uid": item["video_uid"],
            "video_path": item["video_path"],
            "tid": item.get("tid") or "",
            "family": item.get("family") or "",
            "letter": item.get("letter") or "",
            "gold": item.get("gold") or "",
            "question": item.get("question") or "",
            "choices": item.get("choices") or [],
        }
        for item in selected
    ]
    (out / "selected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in slim),
        encoding="utf-8",
    )
    reward_path = (REPO_ROOT.parent / "grpo" / "reward_mcq.py").resolve()
    report = {
        "version": PIPELINE_VERSION,
        "pool": pool_n,
        "train": summarize(selected),
        "val": summarize(val_items),
        "val_overlaps_train": True,
        "files": {
            "train": str(out / "train.parquet"),
            "val": str(out / "val.parquet") if val_rows else "",
            "selected": str(out / "selected.jsonl"),
        },
        "verl": {
            "data.train_files": str(out / "train.parquet"),
            "data.val_files": str(out / "val.parquet") if val_rows else "",
            "data.video_key": "videos",
            "custom_reward_function.path": str(reward_path),
            "custom_reward_function.name": "compute_score_analyze_answer",
        },
        **extra_report,
    }
    atomic_save(report, out / "manifest.json")
    print(json.dumps(report["train"], ensure_ascii=False, indent=2))
    print(f"wrote {out / 'train.parquet'}  n={len(train_rows)}")
    if val_rows:
        print(f"wrote {out / 'val.parquet'}  n={len(val_rows)} (overlap)")
    print(f"wrote {out / 'manifest.json'}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Val-guided train set compilation and quota allocation")
    p.add_argument("--graphs", required=True, help="ST-KG directory for the 600 training videos")
    p.add_argument("--accepted", required=True, help="0-frame blind-probed gap questions jsonl")
    p.add_argument("--out", required=True, help="output directory for train.parquet")
    p.add_argument("--round", type=int, default=1)
    p.add_argument(
        "--val", "--rsi", "--val-guidance", dest="val", default="",
        help="result_aligned.jsonl, val_guidance.json, or val eval directory with by_family accuracy",
    )
    p.add_argument("--total", type=int, default=DEFAULT_TOTAL, help="target round training budget M (default 1312)")
    p.add_argument("--version", default="")
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--no-rebalance", action="store_true")
    p.add_argument("--train-list", required=True,
                   help="json with {\"videos\": [{\"video_uid\": ..., \"video_path\": ...}]}")
    p.add_argument("--val-list", default="",
                   help="optional validation list; when given, train must be disjoint from it")
    args = p.parse_args(argv)

    train_uids = _uids(Path(args.train_list))
    if not train_uids:
        raise SystemExit(f"empty training list: {args.train_list}")
    if args.val_list and (train_uids & _uids(Path(args.val_list))):
        raise SystemExit("training list overlaps the validation list")
    graphs = Path(args.graphs)
    if not graphs.is_dir():
        raise SystemExit(f"missing graphs: {graphs}")

    pool = _old_rows(graphs, train_uids) + _new_rows(Path(args.accepted), train_uids)
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for row in pool:
        by_fam.setdefault(str(row.get("family") or ""), []).append(row)

    per_video_cap = PER_VIDEO_CAP
    val_acc: Dict[str, Any] = {}
    weights: Dict[str, float] = {}
    resolved_val = ""
    if args.val:
        val_path = resolve_val_result(args.val)
        resolved_val = str(val_path)
        val_data = json.loads(val_path.read_text())
        if val_data.get("source_result"):
            resolved_val = str(val_data.get("source_result"))
        val_acc = val_data.get("by_family") or {}
        cap_value = val_data.get("per_video_cap")
        if isinstance(cap_value, dict):
            per_video_cap = int(cap_value.get("items_per_video") or PER_VIDEO_CAP)
        elif cap_value:
            per_video_cap = int(cap_value)

    # Per-video subgraph cap, per motif family (applied during extraction as
    # well; re-applying it here keeps the invariant when guidance is absent).
    capped: Dict[str, List[Dict[str, Any]]] = {}
    for fam in sorted(by_fam):
        capped[fam] = _take(by_fam[fam], len(by_fam[fam]), per_video_cap)
    avail = {fam: len(rows) for fam, rows in capped.items()}

    for fam in avail:
        row = val_acc.get(fam) or {}
        n = int(row.get("n") or 0)
        acc = float(row.get("accuracy") or 0.0)
        # Scarce families (< VAL_MIN_N probes on D_val) are not throttled by
        # 1 - acc: they stay out of `weights` so `_shares` retains all of their
        # valid candidates in `whole` and redistributes the remaining budget
        # across families with n >= VAL_MIN_N by w_f = max(0.05, 1 - acc).
        if val_acc and n >= VAL_MIN_N:
            weights[fam] = max(WEIGHT_FLOOR, 1.0 - acc)

    total = args.total if args.total > 0 else sum(avail.values())
    total = min(total, sum(avail.values()))
    total -= total % 8
    quota = _shares(total, avail, weights) if weights else dict(avail)

    items: List[Dict[str, Any]] = []
    report: Dict[str, Dict[str, Any]] = {}
    taken: Dict[str, set] = {fam: set() for fam in capped}
    fam_order = sorted(capped, key=lambda f: (-weights.get(f, 1.0), f))
    for fam in fam_order:
        got = _take(capped[fam], quota[fam], per_video_cap)
        taken[fam] = {id(r) for r in got}
        report[fam] = {
            "pool": len(by_fam[fam]),
            "capped": len(capped[fam]),
            "quota": quota[fam],
            "take": len(got),
            "val_acc": (val_acc.get(fam) or {}).get("accuracy"),
            "val_n": (val_acc.get(fam) or {}).get("n"),
            "weight": round(weights[fam], 3) if fam in weights else "whole",
        }
        items.extend(got)

    # Residual budget (a family whose supply is below Q_f leaves its share
    # unused) is redistributed by w_f, still under the per-video cap.
    left = total - len(items)
    if left > 0:
        for fam in fam_order:
            if left <= 0:
                break
            rest = [r for r in capped[fam] if id(r) not in taken[fam]]
            extra = _take(rest, left, per_video_cap)
            if extra:
                taken[fam].update(id(r) for r in extra)
                items.extend(extra)
                report[fam]["take"] += len(extra)
                left -= len(extra)
    items = _snap(items)
    print(f"total {len(items)} videos {len({r['video_uid'] for r in items})}")
    for fam, r in report.items():
        print(f"  {fam:10s} pool {r['pool']:4d} capped {r['capped']:4d} take {r['take']:4d} "
              f"val {r['val_acc']} n {r['val_n']} w {r['weight']}")

    seed = f"selfevo-train-vl8b-o3-r{args.round}"
    version = args.version or f"selfevo-1.37-vl8b-o3-r{args.round}-analyze"
    out = Path(args.out)
    _write_export(items, len(pool), out, 64, {
        "version": version,
        "videos": str(args.train_list),
        "graphs": str(graphs),
        "gap": str(args.accepted),
        "by_family_pool_take": report,
        "val_result": resolved_val,
        "mix": (
            "val-guided motif synthesis: deficit weight w_f = max(0.05, 1 - val_acc); "
            "scarce families (val n < 10 or pool < quota) retained in full and residual redistributed by w_f"
            if weights else "whole capped pool"
        ),
        "per_video_cap": {"items_per_video": per_video_cap, "scope": "per motif family"},
        "gap_probe": "3 text-only rollouts; drop when a majority hit the gold letter",
        "prompt": VL8B_THINK_INSTRUCTION,
        "reward": "compute_score_analyze_answer",
        "seed": seed,
    }, shuffle=not args.no_shuffle, rebalance=not args.no_rebalance,
        seed=seed, instruction=VL8B_THINK_INSTRUCTION)
    print(f"wrote {out / 'train.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
