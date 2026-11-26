"""Run the ST-KG construction and val-guided motif sampling pipeline in parallel.

Supports val-guided motif sampling via ``--rsi`` / ``--val-guidance``:
before sampling questions on each video's ST-KG, the per-video extraction
budgets for all motif families are dynamically scaled by the diagnosed
deficits w_f = max(0.05, 1 - acc_f) on the validation set.
"""

from __future__ import annotations

import argparse
import copy
import json
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List

from .config import HERE, PIPELINE_VERSION
from .llm import VLMClient
from .pipeline import _out_dir, apply_rsi_caps, build_parser, run_pipeline
from .video import atomic_save, load_json

_PRINT = Lock()


def _log(msg: str) -> None:
    with _PRINT:
        print(msg, flush=True)


def load_smoke_list(path: str = "", panel: str = "a") -> dict:
    if not path:
        raise SystemExit("--smoke-list is required; there is no built-in video list")
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"missing smoke list: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _family(cov: Dict[str, Any], name: str) -> int:
    fam = cov.get("accepted_by_family") or {}
    return int(fam.get(name) or 0)


def _row(item: Dict[str, Any], cov: Dict[str, Any], error: str = "") -> Dict[str, Any]:
    return {
        "dataset": item.get("dataset") or "",
        "video_uid": item.get("video_uid") or "",
        "ok": not error,
        "error": error,
        "n_events_kept": cov.get("n_events_kept", 0),
        "n_sampled": cov.get("n_sampled", 0),
        "n_cards": cov.get("n_cards", 0),
        "n_facts": cov.get("n_facts", 0),
        "n_order_groups": cov.get("n_order_groups", 0),
        "n_first_pairs": cov.get("n_first_pairs", 0),
        "n_tasks": cov.get("n_tasks", 0),
        "n_accepted": cov.get("n_accepted", 0),
        "n_detail": _family(cov, "detail"),
        "n_order": _family(cov, "order"),
        "n_first": _family(cov, "first"),
        "n_later": _family(cov, "later"),
        "n_count": _family(cov, "count"),
        "n_change": _family(cov, "change"),
        "n_relation": _family(cov, "relation"),
        "n_with": _family(cov, "with"),
        "n_gist": _family(cov, "gist"),
        "n_coarse": cov.get("n_coarse", cov.get("n_events_kept", 0)),
        "n_fine": cov.get("n_fine", cov.get("n_cards", 0)),
        "n_vlm_calls": cov.get("n_vlm_calls", 0),
        "n_vlm_fail": cov.get("n_vlm_fail", 0),
        "reject_reasons": cov.get("reject_reasons") or {},
    }


def _table(rows: List[Dict[str, Any]]) -> str:
    hdr = (
        f"{'uid':<20} {'dataset':<16} {'ev':>3} {'fine':>4} {'facts':>5} "
        f"{'acc':>4} {'det':>3} {'ord':>3} {'fst':>3} {'lat':>3} {'cnt':>3} "
        f"{'chg':>3} {'rel':>3} {'with':>4} {'calls':>5} status"
    )
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        status = "ok" if r.get("ok") else (r.get("error") or "fail")[:40]
        lines.append(
            f"{r.get('video_uid', ''):<20} {r.get('dataset', ''):<16} "
            f"{r.get('n_events_kept', 0):>3} "
            f"{r.get('n_fine', r.get('n_cards', 0)):>4} {r.get('n_facts', 0):>5} "
            f"{r.get('n_accepted', 0):>4} "
            f"{r.get('n_detail', 0):>3} {r.get('n_order', 0):>3} "
            f"{r.get('n_first', 0):>3} {r.get('n_later', 0):>3} "
            f"{r.get('n_count', 0):>3} {r.get('n_change', 0):>3} "
            f"{r.get('n_relation', 0):>3} {r.get('n_with', 0):>4} "
            f"{r.get('n_vlm_calls', 0):>5} "
            f"{status}"
        )
    return "\n".join(lines) + "\n"


def _fill_report(rows: List[Dict[str, Any]]) -> str:
    n = sum(1 for r in rows if r.get("ok"))
    families = ("detail", "order", "first", "later", "count", "change", "relation", "with")
    lines = [f"fill on {n} ok videos:"]
    for fam in families:
        key = f"n_{fam}"
        ge1 = sum(1 for r in rows if r.get("ok") and int(r.get(key) or 0) >= 1)
        ge3 = sum(1 for r in rows if r.get("ok") and int(r.get(key) or 0) >= 3)
        lines.append(f"  {fam:<8} {ge1}/{n} with >=1   {ge3}/{n} with >=3")
    return "\n".join(lines) + "\n"


def _probe_api(args: argparse.Namespace) -> List[str]:
    client = VLMClient(
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
        timeout=min(20.0, float(args.timeout or 20.0)),
        max_concurrency=1,
    )
    return client.probe()


def _select_videos(args: argparse.Namespace) -> List[Dict[str, Any]]:
    listing = load_smoke_list(args.smoke_list, panel=args.panel)
    videos = list(listing.get("videos") or [])
    if args.dataset:
        want = {d.lower().replace("-", "") for d in args.dataset}
        videos = [
            v for v in videos
            if str(v.get("dataset") or "").lower().replace("-", "") in want
        ]
    if args.uids:
        want_uids = {u.strip() for u in args.uids.split(",") if u.strip()}
        videos = [v for v in videos if v.get("video_uid") in want_uids]
    if args.limit:
        videos = videos[: args.limit]
    return videos


def _run_one(
    args: argparse.Namespace,
    item: Dict[str, Any],
    default_root: str,
    index: int,
    total: int,
) -> Dict[str, Any]:
    local = copy.copy(args)
    local.video_uid = item["video_uid"]
    local.video_path = item.get("video_path") or ""
    local.video_root = item.get("video_root") or default_root
    if local.cache_dir:
        local.cache_dir = str(Path(local.cache_dir) / local.video_uid)
    uid = local.video_uid
    _log(f"\n==== [{index}/{total}] {item.get('dataset')} {uid} ====")
    out_dir = _out_dir(local, uid)
    if local.resume and not getattr(local, "reextract", False) and not getattr(local, "resample", False):
        done_file = out_dir / ("graph.json" if local.graph_only else "accepted_questions.json")
        if done_file.is_file() and (out_dir / "coverage.json").is_file():
            cov = load_json(out_dir / "coverage.json", {}) or {}
            _log(f"skip {uid}: {done_file.name} already exists")
            return _row(item, cov)
    try:
        result = run_pipeline(local)
        cov = result.get("coverage") or {}
        _log(f"done {uid}: events={cov.get('n_events_kept', 0)} calls={cov.get('n_vlm_calls', 0)}")
        return _row(item, cov)
    except (Exception, SystemExit) as exc:
        err = str(exc) or type(exc).__name__
        _log(f"FAIL {uid}: {err}")
        traceback.print_exc()
        return _row(item, {}, error=err)


def main(argv=None) -> int:
    base = build_parser()
    base.add_argument("--dataset", action="append", default=[])
    base.add_argument("--uids", default="", help="comma-separated video_uid subset")
    base.add_argument("--limit", type=int, default=0)
    base.add_argument("--panel", default="a", choices=("a", "b", "holdout", "gen"))
    base.add_argument("--smoke-list", default="")
    base.add_argument("--fail-fast", action="store_true")
    base.add_argument("--video-workers", type=int, default=8)
    args = base.parse_args(argv)
    if args.video_workers < 1:
        print("video-workers must be >= 1")
        return 2
    videos = _select_videos(args)
    apply_rsi_caps(args)
    inflight = args.video_workers * max(1, int(args.workers))
    print(
        f"# {PIPELINE_VERSION} parallel n={len(videos)} "
        f"model={args.model} video_workers={args.video_workers} "
        f"api_workers_per_video={args.workers} inflight~{inflight}"
    )

    try:
        models = _probe_api(args)
    except Exception as exc:
        print(f"FAIL: vLLM not reachable at {args.api_base}: {exc}")
        return 1
    print(f"# api models={models}")

    default_root = args.video_root
    rows: List[Dict[str, Any] | None] = [None] * len(videos)
    failed = False
    with ThreadPoolExecutor(max_workers=args.video_workers) as pool:
        futures = {
            pool.submit(_run_one, args, item, default_root, i + 1, len(videos)): i
            for i, item in enumerate(videos)
        }
        for fut in as_completed(futures):
            i = futures[fut]
            row = fut.result()
            rows[i] = row
            if not row.get("ok"):
                failed = True
                if args.fail_fast:
                    for pending in futures:
                        pending.cancel()
                    break

    model = (args.model or "model").replace("/", "_")
    out_root = Path(args.output_root) / model
    out_root.mkdir(parents=True, exist_ok=True)
    tag = args.panel if not args.smoke_list else Path(args.smoke_list).stem
    done = [r for r in rows if r is not None]
    summary = {
        "version": PIPELINE_VERSION,
        "model": args.model,
        "panel": tag,
        "video_workers": args.video_workers,
        "val_guidance": getattr(args, "rsi", "") or "",
        "n": len(done),
        "n_ok": sum(1 for r in done if r.get("ok")),
        "rows": done,
    }
    table = _table(done)
    fill = _fill_report(done)
    summary["fill"] = fill
    text = table + "\n" + fill
    atomic_save(summary, out_root / f"smoke_summary_{tag}.json")
    (out_root / f"smoke_summary_{tag}.txt").write_text(text, encoding="utf-8")
    print("\n==== smoke summary ====")
    print(text, end="")
    return 0 if done and not failed and all(r.get("ok") for r in done) else 1


if __name__ == "__main__":
    raise SystemExit(main())
