"""Whole-video dense pass: labeled frames → timestamped chronicle (coarse).

Each event has times, who is in view, and what they do. Detail facts are
not written here; a later closer look on each kept span fills the fine graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import (
    CHRONICLE_CONTRACT,
    CHRONICLE_MAX_FRAMES,
    CHRONICLE_MAX_SIDE,
    CHRONICLE_MAX_TOKENS,
    CHRONICLE_MIN_INTERVAL,
    MAX_CHRONICLE_EVENTS,
    MIN_ACTION_SPAN,
    MIN_BEAT_SEC,
    MIN_CARD_CONFIDENCE,
)
from .llm import VLMClient, json_bool
from .observe import _clamp_span, _parse_entities, _parse_facts, _parse_scene
from .prompts import CHRONICLE_SYSTEM, CHRONICLE_USER
from .text import looks_like_frame_meta, looks_like_scene_cut
from .video import atomic_save, build_frame_parts, uniform_timestamps
_MIN_ACTION_SPAN = MIN_ACTION_SPAN  # runtime-tunable for densify tests
from .world import assign_persistent_ids, card_facts


def chronicle_frame_count(
    duration: float,
    max_frames: int = CHRONICLE_MAX_FRAMES,
    min_interval: float = CHRONICLE_MIN_INTERVAL,
) -> int:
    """At most one frame per min_interval, and never more than max_frames."""
    if duration <= 0:
        return 1
    n_by_gap = int(duration / min_interval) + 1
    return max(1, min(int(max_frames), n_by_gap))


def chronicle_timestamps(
    duration: float,
    max_frames: int = CHRONICLE_MAX_FRAMES,
    min_interval: float = CHRONICLE_MIN_INTERVAL,
) -> List[float]:
    n = chronicle_frame_count(duration, max_frames, min_interval)
    return uniform_timestamps(0.0, float(duration), n)


def snap_to_timestamps(t: float, timestamps: Sequence[float], duration: float) -> float:
    t = min(max(float(t), 0.0), float(duration))
    if not timestamps:
        return round(t, 2)
    return round(min(timestamps, key=lambda x: abs(x - t)), 2)


def _drop_reason(event: Dict[str, Any], n_ok: int) -> str:
    sent = str(event.get("sentence") or "").strip()
    if not sent:
        return "empty_sentence"
    if n_ok < 4:
        return "too_few_frames"
    if event.get("talking_head"):
        return "talking_head"
    if event.get("text_card"):
        return "text_card"
    if not event.get("one_scene"):
        return "multi_scene"
    if looks_like_frame_meta(sent) or looks_like_scene_cut(sent):
        return "multi_scene"
    if float(event.get("confidence") or 0) < MIN_CARD_CONFIDENCE:
        return "low_confidence"
    return ""


def _clip_overlaps(events: List[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    """Keep events in time order. If two overlap, keep the later only as a
    real leftover stretch — not a short stub of the same interval."""
    out: List[Dict[str, Any]] = []
    last_end = 0.0
    for ev in events:
        orig0 = float(ev["span"][0])
        orig1 = float(ev["span"][1])
        orig_len = max(orig1 - orig0, 1e-6)
        t0 = max(orig0, last_end)
        t1 = min(orig1, duration)
        kept_len = t1 - t0
        if kept_len < MIN_BEAT_SEC:
            continue
        if kept_len / orig_len < 0.5:
            continue
        row = dict(ev)
        span = [round(t0, 2), round(t1, 2)]
        row["span"] = span
        row["window"] = span
        row["t0"] = span[0]
        row["t1"] = span[1]
        out.append(row)
        last_end = t1
    return out


def _spread_cap(events: List[Dict[str, Any]], max_n: int) -> List[Dict[str, Any]]:
    if len(events) <= max_n:
        return events
    n = len(events)
    idxs = sorted({round(i * (n - 1) / (max_n - 1)) for i in range(max_n)})
    return [events[i] for i in idxs]


def parse_chronicle(
    parsed: Dict[str, Any],
    duration: float,
    timestamps: Sequence[float],
    n_ok: int,
    max_events: int = MAX_CHRONICLE_EVENTS,
) -> List[Dict[str, Any]]:
    raw_rows = parsed.get("events") or parsed.get("beats") or []
    events: List[Dict[str, Any]] = []
    for i, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            continue
        try:
            t0 = float(row.get("t0", (row.get("span") or [0, 0])[0]))
            t1 = float(row.get("t1", (row.get("span") or [0, 0])[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if t1 < t0:
            t0, t1 = t1, t0
        t0 = snap_to_timestamps(t0, timestamps, duration)
        t1 = snap_to_timestamps(t1, timestamps, duration)
        if t1 - t0 < _MIN_ACTION_SPAN:
            t1 = min(duration, t0 + _MIN_ACTION_SPAN)
        span = _clamp_span([t0, t1], 0.0, duration)
        entities = _parse_entities(row)
        facts = _parse_facts(row, entities)
        scene = _parse_scene(row)
        try:
            confidence = float(row.get("confidence") or 0.85)
        except (TypeError, ValueError):
            confidence = 0.85
        event = {
            "draft_id": f"E{i + 1:03d}",
            "window": span,
            "span": span,
            "t0": span[0],
            "t1": span[1],
            "sentence": str(row.get("sentence") or "").strip(),
            "scene": scene,
            "entities": entities,
            "facts": facts,
            "fact": facts[0] if facts else {},
            "talking_head": json_bool(row, "talking_head", False),
            "one_scene": json_bool(row, "one_scene", True),
            "text_card": json_bool(row, "text_card", False),
            "confidence": confidence,
            "supported": False,
            "drop_reason": "",
            "n_frames": n_ok,
            "chronicle_contract": CHRONICLE_CONTRACT,
        }
        reason = _drop_reason(event, n_ok)
        if reason:
            event["drop_reason"] = reason
        else:
            event["supported"] = True
        events.append(event)
    events.sort(key=lambda e: float(e["span"][0]))
    kept = [e for e in events if e.get("supported")]
    dropped = [e for e in events if not e.get("supported")]
    kept = _clip_overlaps(kept, duration)
    kept = _spread_cap(kept, max_events)
    for i, ev in enumerate(kept):
        ev["draft_id"] = f"E{i + 1:03d}"
        ev["supported"] = True
        ev["drop_reason"] = ""
    out = dropped + kept
    out.sort(key=lambda e: float(e["span"][0]))
    assign_persistent_ids(out)
    return out


def events_to_cards(events: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Index kept chronicle events as coarse cards. No sentence-overlap collapse
    (that merged different climbers whose captions share 'shirtless man')."""
    out: List[Dict[str, Any]] = []
    n = 0
    for ev in events:
        if not ev.get("supported"):
            continue
        n += 1
        row = dict(ev)
        row["id"] = f"C{n:03d}"
        row["layer"] = "coarse"
        facts = []
        for i, fact in enumerate(card_facts(row), 1):
            facts.append(dict(fact, fid=f"{row['id']}-F{i}"))
        row["facts"] = facts
        row["fact"] = facts[0] if facts else {}
        out.append(row)
    return out


def write_chronicle(
    duration: float,
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    max_events: int = MAX_CHRONICLE_EVENTS,
    max_frames: int = CHRONICLE_MAX_FRAMES,
    max_tokens: int = CHRONICLE_MAX_TOKENS,
    debug_path: Path | None = None,
) -> List[Dict[str, Any]]:
    ts = chronicle_timestamps(duration, max_frames=max_frames)
    times = ", ".join(f"{t:.1f}" for t in ts)
    parts, ok = build_frame_parts(
        video_path, ts, cache_dir, video_uid,
        image_mode=image_mode,
        intro=(
            "Frames cover the whole video. Each label is that frame's time. "
            "Write a timestamped chronicle, not a plot essay."
        ),
        labels=[f"[t={t:.1f}s]:" for t in ts],
        max_side=CHRONICLE_MAX_SIDE,
        max_images=len(ts),
    )
    messages = [
        {"role": "system", "content": CHRONICLE_SYSTEM},
        {"role": "user", "content": parts + [{
            "type": "text",
            "text": CHRONICLE_USER.format(
                duration=duration,
                n_frames=len(ok) or len(ts),
                times=times,
            ),
        }]},
    ]
    parsed, raw, finish = client.chat_json(messages, max_tokens=max_tokens)
    if not (parsed.get("events") or parsed.get("beats")):
        nudge = list(messages)
        nudge.append({
            "role": "user",
            "content": (
                "The events list was empty. Write timestamped events that "
                "cover the video. JSON only."
            ),
        })
        parsed, raw, finish = client.chat_json(nudge, max_tokens=max_tokens)
    timestamps = list(ok) if ok else ts
    events = parse_chronicle(
        parsed, duration, timestamps, n_ok=len(ok), max_events=max_events,
    )
    for ev in events:
        ev["raw_finish"] = finish
        ev["n_sampled"] = len(ts)
    if events and raw and not any(e.get("supported") for e in events):
        events[0]["raw"] = raw[:2000]
    # Empty chronicle previously discarded raw, so truncation vs empty
    # content could not be told apart. Keep a short sidecar.
    if debug_path is not None:
        text = raw or ""
        atomic_save(
            {
                "finish": finish,
                "n_ok_frames": len(ok),
                "n_timestamps": len(ts),
                "n_events": len(events),
                "n_kept": sum(1 for e in events if e.get("supported")),
                "parsed_keys": list(parsed) if isinstance(parsed, dict) else [],
                "has_events_key": bool(parsed.get("events") or parsed.get("beats")),
                "raw_len": len(text),
                "raw_head": text[:4000],
                "raw_tail": text[-2000:] if len(text) > 4000 else "",
            },
            debug_path,
        )
    return events
