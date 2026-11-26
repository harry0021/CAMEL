from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from .choices import attach_mcq_batch
from .chronicle import events_to_cards, write_chronicle
from .config import (
    CHRONICLE_CONTRACT,
    CHRONICLE_MAX_FRAMES,
    CHRONICLE_MAX_TOKENS,
    DEFAULT_API_BASE,
    DEFAULT_API_KEY,
    DEFAULT_CG_VIDEO_ROOT,
    DEFAULT_IMAGE_MODE,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_ROOT,
    ENABLE_REASON,
    FINE_CONTRACT,
    MAX_ACT_AFTER_TASKS,
    MAX_BETWEEN_TASKS,
    MAX_CAUSE_TASKS,
    MAX_CHANGE_TASKS,
    MAX_CHRONICLE_EVENTS,
    MAX_COUNT_FAR_TASKS,
    MAX_COUNT_TASKS,
    MAX_FIRST_TASKS,
    MAX_GIST_TASKS,
    MAX_LATER_TASKS,
    MAX_LOCAL_TASKS,
    MAX_ORDER_TASKS,
    MAX_RELATION_TASKS,
    MAX_SPLIT_TASKS,
    MAX_WITH_TASKS,
    OBSERVE_MAX_TOKENS,
    PIPELINE_VERSION,
)
from .graph import build_graph, causal_pairs, fuse_event_cards
from .llm import VLMClient
from .masks import drop_generic_first_options, sample_tasks
from .observe import refine_events
from .probes import batch_text_probe
from .video import atomic_save, ffprobe_duration, load_json, resolve_video_path
from .world import card_facts


def _out_dir(args: argparse.Namespace, video_uid: str) -> Path:
    root = Path(args.output_root)
    model = (args.model or DEFAULT_MODEL).replace("/", "_")
    return root / model / video_uid


def _preview(
    coarse: List[Dict[str, Any]],
    fine: List[Dict[str, Any]],
    tasks: List[Dict[str, Any]],
    questions: List[Dict[str, Any]],
    graph: Optional[Dict[str, Any]] = None,
    events: Optional[List[Dict[str, Any]]] = None,
) -> str:
    lines = [f"version {PIPELINE_VERSION}", ""]
    if events:
        kept_n = sum(1 for e in events if e.get("supported"))
        lines.append(f"== chronicle == events={len(events)} kept={kept_n}")
        for ev in events:
            flag = "KEEP" if ev.get("supported") else f"DROP {ev.get('drop_reason')}"
            lines.append(
                f"  [{flag}] {ev.get('draft_id')} "
                f"[{ev.get('t0')}, {ev.get('t1')}] {ev.get('sentence')}"
            )
        lines.append("")
    if graph:
        lines.append(
            f"== event graph == mentions={graph.get('n_mentions', 0)} "
            f"same_cand={graph.get('n_same_cand', 0)} "
            f"acts_on={graph.get('n_acts_on', 0)} "
            f"order={graph.get('n_order_groups', 0)} "
            f"first={graph.get('n_first_pairs', 0)} "
            f"later={graph.get('n_later_pairs', 0)} "
            f"cause={graph.get('n_causal_pairs', 0)} "
            f"count={graph.get('n_count_groups', 0)} "
            f"with={graph.get('n_with_pairs', 0)} "
            f"rel={graph.get('n_relation_triples', 0)} "
            f"reason_walks={graph.get('n_reason_walks', 0)}"
        )
        lines.append("")
    lines.append("== event cards ==")
    for card in coarse:
        lines.append(f"  {card.get('id')} {card.get('span')} {card.get('sentence')}")
    lines.append("")
    lines.append("== questions ==")
    for rec in questions:
        flag = "OK" if rec.get("ok") else f"NO {rec.get('reject_reason')}"
        lines.append(
            f"  [{flag}] {rec.get('tid')} {rec.get('family') or rec.get('difficulty')} "
            f"{rec.get('question')} → {rec.get('answer')}"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def _mark_ok(tasks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for rec in tasks:
        row = dict(rec)
        row["ok"] = True
        row["reject_reason"] = ""
        out.append(row)
    return out


def _quality_summary(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    accepted = [r for r in records if r.get("ok")]
    reasons: Dict[str, int] = {}
    by_diff: Dict[str, int] = {}
    by_family: Dict[str, int] = {}
    for rec in records:
        if rec.get("ok"):
            d = rec.get("difficulty") or "?"
            by_diff[d] = by_diff.get(d, 0) + 1
            fam = rec.get("family") or "?"
            by_family[fam] = by_family.get(fam, 0) + 1
        else:
            reason = rec.get("reject_reason") or "unknown"
            reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "n_tasks": len(records),
        "n_accepted": len(accepted),
        "accepted_by_family": by_family,
        "accepted_by_difficulty": by_diff,
        "reject_reasons": reasons,
    }


def _chronicle_counts(
    events: List[Dict[str, Any]],
    coarse: List[Dict[str, Any]],
    fine: List[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "n_windows": len(coarse),
        "n_events": len(events),
        "n_events_kept": sum(1 for e in events if e.get("supported")),
        "n_sampled": (events[0].get("n_sampled") if events else 0) or 0,
        "n_beats": len(events),
        "n_beats_kept": sum(1 for e in events if e.get("supported")),
        "n_coarse": len(coarse),
        "n_fine": len(fine),
        "chronicle_finish": (events[0].get("raw_finish") if events else "") or "",
    }


def _usable_fine(cards: List[Dict[str, Any]]) -> bool:
    return bool(cards) and all(
        (c.get("layer") == "fine" or c.get("n_fine_frames"))
        and c.get("observe_contract") == FINE_CONTRACT
        for c in cards
    )


def _usable_chronicle(events: List[Dict[str, Any]]) -> bool:
    kept = [e for e in events if e.get("supported")]
    if not kept:
        return False
    return all(e.get("chronicle_contract") == CHRONICLE_CONTRACT for e in kept)


def _write_chronicle_debug(out_dir: Path, events: List[Dict[str, Any]], coarse: List[Dict[str, Any]]) -> None:
    drop_reasons: Dict[str, int] = {}
    for ev in events:
        if not ev.get("supported"):
            r = ev.get("drop_reason") or "unknown"
            drop_reasons[r] = drop_reasons.get(r, 0) + 1
    atomic_save(
        {
            "n_events": len(events),
            "n_kept": len(coarse),
            "n_sampled": (events[0].get("n_sampled") if events else 0) or 0,
            "drop_reasons": drop_reasons,
        },
        out_dir / "cards_debug.json",
    )


FAMILY_CAPS = {
    "A": ("max_1hop",),
    "detail": ("max_1hop",),
    "B": ("max_with", "max_relation"),
    "with": ("max_with",),
    "relation": ("max_relation",),
    "C": ("max_later", "max_act_after"),
    "later": ("max_later",),
    "act_after": ("max_act_after",),
    "D": ("max_first", "max_order", "max_between"),
    "first": ("max_first",),
    "order": ("max_order",),
    "between": ("max_between",),
    "E": ("max_count", "max_count_far"),
    "count": ("max_count",),
    "count_far": ("max_count_far",),
    "F": ("max_change", "max_cause"),
    "change": ("max_change",),
    "cause": ("max_cause",),
    "G": ("max_gist",),
    "gist": ("max_gist",),
}
SAMPLE_CAP_ATTRS = (
    "max_1hop", "max_order", "max_first", "max_later",
    "max_count", "max_count_far", "max_change", "max_act_after",
    "max_cause", "max_with", "max_relation", "max_between", "max_gist",
)
RSI_CAP_ATTRS = (
    "max_1hop", "max_order", "max_first", "max_later",
    "max_count", "max_count_far", "max_change", "max_act_after",
    "max_with", "max_relation", "max_between",
)


def _purge_video_frames(cache_dir: Path, out_dir: Path) -> None:
    try:
        cache = cache_dir.resolve()
        default = (out_dir / "frames").resolve()
        if cache != default or not cache.is_dir():
            return
        shutil.rmtree(cache)
    except OSError:
        return


def parse_families(raw: str) -> List[str]:
    tokens: List[str] = []
    for part in (raw or "").replace(";", ",").split(","):
        token = part.strip()
        if not token:
            continue
        tokens.append(token.upper() if len(token) == 1 else token.lower())
    unknown = [t for t in tokens if t not in FAMILY_CAPS]
    if unknown:
        raise SystemExit(f"unknown family token(s): {unknown}")
    return tokens


def apply_family_caps(args: argparse.Namespace) -> argparse.Namespace:
    raw = getattr(args, "families", "") or ""
    tokens = parse_families(raw)
    if not tokens:
        return args
    keep = set()
    for token in tokens:
        keep.update(FAMILY_CAPS[token])
    for attr in SAMPLE_CAP_ATTRS:
        if attr not in keep:
            setattr(args, attr, 0)
    return args


def apply_rsi_caps(args: argparse.Namespace) -> argparse.Namespace:
    """Overlay per-family sample caps from the previous round's val eval."""
    if getattr(args, "_rsi_applied", False):
        return args
    path = getattr(args, "rsi", "") or getattr(args, "val_guidance", "") or ""
    if not path:
        return args
    from .rsi_from_val import load_or_compute_guidance
    guidance = load_or_compute_guidance(path)
    flags = guidance.get("next_generation_flags") or {}
    if not flags:
        raise SystemExit(f"--rsi {path} has no next_generation_flags / by_family")
    for attr in RSI_CAP_ATTRS:
        if attr in flags:
            setattr(args, attr, int(flags[attr]))
    args._rsi_applied = True
    args._val_guidance_data = guidance
    print(
        "# val-guided caps "
        + " ".join(f"{k}={getattr(args, k, 0)}" for k in RSI_CAP_ATTRS)
    )
    return args


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    apply_rsi_caps(args)
    apply_family_caps(args)
    video_uid = args.video_uid
    video_path = resolve_video_path(
        video_uid, args.video_root, args.video_path,
    )
    if not video_path or not os.path.isfile(video_path):
        raise SystemExit(f"video not found for {video_uid!r}")
    duration = ffprobe_duration(video_path)
    if args.max_seconds and args.max_seconds > 0:
        duration = min(duration, float(args.max_seconds))
    out_dir = _out_dir(args, video_uid)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "frames"
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = VLMClient(
        api_base=args.api_base,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        max_concurrency=args.workers,
    )
    meta = {
        "version": PIPELINE_VERSION,
        "video_uid": video_uid,
        "video_path": video_path,
        "duration": duration,
        "model": args.model,
        "api_base": args.api_base,
        "chronicle_max_tokens": getattr(args, "chronicle_max_tokens", None) or CHRONICLE_MAX_TOKENS,
        "observe_max_tokens": getattr(args, "observe_max_tokens", None) or OBSERVE_MAX_TOKENS,
    }
    atomic_save(meta, out_dir / "meta.json")

    coarse_path = out_dir / "coarse_cards.json"
    fine_path = out_dir / "fine_cards.json"
    cards_path = out_dir / "cards.json"
    chronicle_path = out_dir / "chronicle.json"
    events: List[Dict[str, Any]] = []
    coarse: List[Dict[str, Any]] = []
    fine: List[Dict[str, Any]] = []
    fine_raw: List[Dict[str, Any]] = []

    resume_ok = args.resume and chronicle_path.is_file() and not args.reextract
    if resume_ok:
        events = load_json(chronicle_path)
        if not _usable_chronicle(events):
            events = []
        else:
            if coarse_path.is_file():
                coarse = load_json(coarse_path)
            else:
                coarse = events_to_cards(events)
                atomic_save(coarse, coarse_path)
            if fine_path.is_file() and _usable_fine(load_json(fine_path)):
                fine = load_json(fine_path)
            elif cards_path.is_file() and _usable_fine(load_json(cards_path)):
                fine = load_json(cards_path)
                atomic_save(fine, fine_path)
    if not events:
        events = write_chronicle(
            duration, video_path, client, cache_dir, video_uid,
            args.image_mode,
            max_events=args.max_windows or MAX_CHRONICLE_EVENTS,
            max_frames=getattr(args, "max_frames", None) or CHRONICLE_MAX_FRAMES,
            max_tokens=getattr(args, "chronicle_max_tokens", None) or CHRONICLE_MAX_TOKENS,
            debug_path=out_dir / "chronicle_raw.json",
        )
        atomic_save(events, chronicle_path)
        coarse = events_to_cards(events)
        atomic_save(coarse, coarse_path)
        _write_chronicle_debug(out_dir, events, coarse)

    if not fine:
        fine, fine_raw = refine_events(
            coarse, video_path, client, cache_dir, video_uid,
            args.image_mode, args.workers,
            max_tokens=getattr(args, "observe_max_tokens", None) or OBSERVE_MAX_TOKENS,
        )
        atomic_save(fine, fine_path)
        atomic_save(fine_raw, out_dir / "fine_debug.json")
    elif not fine_raw:
        debug_path = out_dir / "fine_debug.json"
        if debug_path.is_file():
            fine_raw = load_json(debug_path)
    atomic_save(fine, cards_path)

    event_cards = fuse_event_cards(coarse, fine, fine_raw)
    atomic_save(event_cards, out_dir / "event_cards.json")
    graph = build_graph(event_cards)
    cause_rows = causal_pairs(event_cards, fine)
    graph["causal_pairs"] = [
        {
            "early_card": a["id"],
            "late_card": b["id"],
            "name": ea.get("name") or "",
            "early_fact": fact.get("answer") or "",
            "late_role": eb.get("role") or "",
        }
        for a, b, ea, eb, fact in cause_rows
    ]
    graph["n_causal_pairs"] = len(cause_rows)
    atomic_save(graph, out_dir / "graph.json")
    fine_graph = build_graph(fine)
    atomic_save(fine_graph, out_dir / "fine_graph.json")

    if args.graph_only:
        preview = _preview(event_cards, fine, [], [], graph=graph, events=events)
        (out_dir / "preview.txt").write_text(preview, encoding="utf-8")
        coverage = {
            "version": PIPELINE_VERSION,
            "duration": duration,
            **_chronicle_counts(events, coarse, fine),
            "n_cards": len(fine),
            "n_facts": sum(len(card_facts(c)) for c in fine),
            "n_mentions": graph.get("n_mentions", 0),
            "n_order_groups": graph.get("n_order_groups", 0),
            "n_first_pairs": graph.get("n_first_pairs", 0),
            "n_later_pairs": graph.get("n_later_pairs", 0),
            "n_causal_pairs": graph.get("n_causal_pairs", 0),
            "n_count_groups": graph.get("n_count_groups", 0),
            "n_with_pairs": graph.get("n_with_pairs", 0),
            "n_relation_triples": graph.get("n_relation_triples", 0),
            "n_acts_on": graph.get("n_acts_on", 0),
            "n_reason_walks": graph.get("n_reason_walks", 0),
            "n_vlm_calls": client.n_calls,
            "n_vlm_fail": client.n_fail,
        }
        atomic_save(coverage, out_dir / "coverage.json")
        if not getattr(args, "keep_frames", False):
            _purge_video_frames(cache_dir, out_dir)
        return {
            "out_dir": str(out_dir),
            "cards": fine,
            "coarse": event_cards,
            "coverage": coverage,
        }

    tasks = sample_tasks(
        event_cards, video_path, client, cache_dir, video_uid, args.image_mode,
        max_local=args.max_1hop,
        max_order=args.max_order,
        max_first=args.max_first,
        max_later=getattr(args, "max_later", MAX_LATER_TASKS),
        max_count=getattr(args, "max_count", MAX_COUNT_TASKS),
        max_change=getattr(args, "max_change", MAX_CHANGE_TASKS),
        max_cause=getattr(args, "max_cause", MAX_CAUSE_TASKS),
        max_with=getattr(args, "max_with", MAX_WITH_TASKS),
        max_relation=getattr(args, "max_relation", MAX_RELATION_TASKS),
        max_split=args.max_2hop,
        enable_reason=args.enable_reason,
        fine_cards=fine,
        max_gist=getattr(args, "max_gist", MAX_GIST_TASKS),
    )
    tasks = attach_mcq_batch(tasks, event_cards, fine)
    tasks = drop_generic_first_options(tasks, event_cards)
    atomic_save(tasks, out_dir / "tasks.json")

    if getattr(args, "no_probe", False):
        questions = _mark_ok(tasks)
    else:
        questions = batch_text_probe(
            tasks, video_path, client, cache_dir, video_uid, args.image_mode,
        )
    atomic_save(questions, out_dir / "questions.json")
    accepted = [r for r in questions if r.get("ok")]
    atomic_save(accepted, out_dir / "accepted_questions.json")
    qsum = _quality_summary(questions)
    atomic_save(qsum, out_dir / "quality_report.json")

    preview = _preview(event_cards, fine, tasks, questions, graph, events)
    (out_dir / "preview.txt").write_text(preview, encoding="utf-8")
    coverage = {
        "version": PIPELINE_VERSION,
        "duration": duration,
        **_chronicle_counts(events, coarse, fine),
        "n_cards": len(fine),
        "n_facts": sum(len(card_facts(c)) for c in fine),
        "n_mentions": graph.get("n_mentions", 0),
        "n_order_groups": graph.get("n_order_groups", 0),
        "n_first_pairs": graph.get("n_first_pairs", 0),
        "n_later_pairs": graph.get("n_later_pairs", 0),
        "n_causal_pairs": graph.get("n_causal_pairs", 0),
        "n_count_groups": graph.get("n_count_groups", 0),
        "n_with_pairs": graph.get("n_with_pairs", 0),
        "n_relation_triples": graph.get("n_relation_triples", 0),
        "n_acts_on": graph.get("n_acts_on", 0),
        "n_reason_walks": graph.get("n_reason_walks", 0),
        "n_tasks": len(tasks),
        "n_accepted": qsum.get("n_accepted", 0),
        "accepted_by_family": qsum.get("accepted_by_family") or {},
        "accepted_by_difficulty": qsum.get("accepted_by_difficulty") or {},
        "reject_reasons": qsum.get("reject_reasons") or {},
        "n_vlm_calls": client.n_calls,
        "n_vlm_fail": client.n_fail,
    }
    atomic_save(coverage, out_dir / "coverage.json")
    if not getattr(args, "keep_frames", False):
        _purge_video_frames(cache_dir, out_dir)
    return {
        "out_dir": str(out_dir),
        "cards": fine,
        "coarse": coarse,
        "event_cards": event_cards,
        "tasks": tasks,
        "questions": questions,
        "accepted": accepted,
        "coverage": coverage,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Coarse chronicle + per-event fine look + val-guided motif sampling, one VLM",
    )
    p.add_argument("--video-uid", default="")
    p.add_argument("--video-path", default="")
    p.add_argument("--video-root", default=DEFAULT_CG_VIDEO_ROOT)
    p.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--cache-dir", default="")
    p.add_argument("--api-base", default=DEFAULT_API_BASE)
    p.add_argument("--api-key", default=DEFAULT_API_KEY)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--image-mode", default=DEFAULT_IMAGE_MODE, choices=("file", "base64"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--max-windows", type=int, default=MAX_CHRONICLE_EVENTS)
    p.add_argument("--max-frames", type=int, default=CHRONICLE_MAX_FRAMES)
    p.add_argument("--chronicle-max-tokens", type=int, default=CHRONICLE_MAX_TOKENS)
    p.add_argument("--observe-max-tokens", type=int, default=OBSERVE_MAX_TOKENS)
    p.add_argument("--max-seconds", type=float, default=0.0)
    p.add_argument("--max-1hop", type=int, default=MAX_LOCAL_TASKS)
    p.add_argument("--max-order", type=int, default=MAX_ORDER_TASKS)
    p.add_argument("--max-first", type=int, default=MAX_FIRST_TASKS)
    p.add_argument("--max-later", type=int, default=MAX_LATER_TASKS)
    p.add_argument("--max-count", type=int, default=MAX_COUNT_TASKS)
    p.add_argument("--max-count-far", type=int, default=MAX_COUNT_FAR_TASKS)
    p.add_argument("--max-change", type=int, default=MAX_CHANGE_TASKS)
    p.add_argument("--max-act-after", type=int, default=MAX_ACT_AFTER_TASKS)
    p.add_argument("--max-cause", type=int, default=MAX_CAUSE_TASKS)
    p.add_argument("--max-with", type=int, default=MAX_WITH_TASKS)
    p.add_argument("--max-relation", type=int, default=MAX_RELATION_TASKS)
    p.add_argument("--max-between", type=int, default=MAX_BETWEEN_TASKS)
    p.add_argument("--max-gist", type=int, default=MAX_GIST_TASKS)
    p.add_argument("--families", default="", help="comma-separated A–G letters or family names")
    p.add_argument(
        "--rsi", "--val-guidance", dest="rsi", default="",
        help="val_guidance.json or result_aligned.jsonl; sets per-video motif extraction caps",
    )
    p.add_argument("--max-2hop", type=int, default=MAX_SPLIT_TASKS)
    p.add_argument("--enable-reason", action="store_true", default=ENABLE_REASON)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reextract", action="store_true")
    p.add_argument("--resample", action="store_true")
    p.add_argument("--graph-only", action="store_true")
    p.add_argument("--no-probe", action="store_true")
    p.add_argument("--no-answer", action="store_true")
    p.add_argument("--no-evolve", action="store_true")
    p.add_argument("--keep-frames", action="store_true")
    return p
