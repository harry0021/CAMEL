"""Spread windows across the video. One window → one observation card."""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import (
    DRAFT_FRAMES,
    DRAFT_OVERLAP,
    DRAFT_SEC,
    FINE_CONTRACT,
    FINE_MAX_FRAMES,
    FINE_MIN_INTERVAL,
    GENERIC_ANSWERS,
    MAX_DRAFT_WINDOWS,
    MAX_ENTITIES_PER_CARD,
    MAX_FACTS_PER_CARD,
    MAX_RELATIONS_PER_CARD,
    MAX_SCENE_WORDS,
    MAX_SIDE,
    MIN_ACTION_SPAN,
    OBSERVE_MAX_TOKENS,
    MIN_CARD_CONFIDENCE,
    MIN_ROLE_WORDS,
    MAX_ROLE_WORDS,
)
from .llm import VLMClient, json_bool
from .prompts import OBSERVE_SYSTEM, OBSERVE_USER
from .text import (
    answer_echoes_question, answer_restates_referring, concrete_answer, content_overlap,
    has_clock, is_question, kind_of, looks_like_frame_meta,
    looks_like_overlay_answer, looks_like_overlay_question, looks_like_role,
    looks_like_scene_cut, mention_in_text, vague_question,
)
from .video import build_frame_parts, uniform_timestamps
from .world import card_facts, parse_pid


def draft_windows(
    duration: float,
    max_windows: int = MAX_DRAFT_WINDOWS,
    draft_sec: float = DRAFT_SEC,
    overlap: float = DRAFT_OVERLAP,
) -> List[Dict[str, Any]]:
    if duration <= 1.0:
        return [{"draft_id": "W001", "t0": 0.0, "t1": max(duration, 0.5)}]
    span = min(draft_sec, duration)
    if duration <= span * 1.15:
        return [{"draft_id": "W001", "t0": 0.0, "t1": round(duration, 2)}]
    step = max(1.0, span - overlap)
    n_seq = int(math.ceil((duration - span) / step)) + 1
    if n_seq <= max_windows:
        starts = [i * step for i in range(n_seq)]
    else:
        starts = [
            i * (duration - span) / (max_windows - 1)
            for i in range(max_windows)
        ]
    out: List[Dict[str, Any]] = []
    for i, start in enumerate(starts):
        t0 = max(0.0, min(start, max(0.0, duration - 0.5)))
        t1 = min(duration, t0 + span)
        if t1 - t0 < 3.0:
            continue
        out.append({
            "draft_id": f"W{i + 1:03d}",
            "t0": round(t0, 2),
            "t1": round(t1, 2),
        })
    return out


def fine_frame_count(
    t0: float,
    t1: float,
    max_frames: int = FINE_MAX_FRAMES,
    min_interval: float = FINE_MIN_INTERVAL,
) -> int:
    """Dense look inside one coarse event: at most one frame per min_interval."""
    duration = max(0.0, float(t1) - float(t0))
    if duration <= 0:
        return 1
    n_by_gap = int(duration / min_interval) + 1
    return max(4, min(int(max_frames), n_by_gap))


def _clamp_span(raw: Any, t0: float, t1: float) -> List[float]:
    try:
        a, b = float(raw[0]), float(raw[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return [round(t0, 2), round(t1, 2)]
    if b < a:
        a, b = b, a
    a = min(max(a, t0), t1)
    b = min(max(b, t0), t1)
    if b - a < MIN_ACTION_SPAN:
        mid = (a + b) / 2.0 if b > a else (t0 + t1) / 2.0
        a = max(t0, mid - MIN_ACTION_SPAN / 2.0)
        b = min(t1, a + MIN_ACTION_SPAN)
    if b <= a:
        return [round(t0, 2), round(t1, 2)]
    return [round(a, 2), round(b, 2)]


def _parse_entities(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(parsed.get("entities") or [], 1):
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        slot = str(row.get("slot") or f"E{i}").strip() or f"E{i}"
        role = str(row.get("role") or "").strip().rstrip(".")
        entity = {
            "slot": slot,
            "name": name,
            "kind": kind_of(name, str(row.get("kind") or "")),
            "role": role if looks_like_role(role, MIN_ROLE_WORDS, MAX_ROLE_WORDS) else "",
        }
        pid = parse_pid(row.get("id") or row.get("pid") or "")
        if pid:
            entity["pid"] = pid
        out.append(entity)
        if len(out) >= MAX_ENTITIES_PER_CARD:
            break
    return out


def _parse_scene(parsed: Dict[str, Any]) -> str:
    """Short setting label. Used to keep order/gist options inside one place."""
    scene = re.sub(r"\s+", " ", str(parsed.get("scene") or "").strip()).rstrip(".")
    if not scene:
        return ""
    n = len(scene.split())
    if n < 1 or n > MAX_SCENE_WORDS:
        return ""
    if has_clock(scene) or looks_like_frame_meta(scene):
        return ""
    return scene.lower()


def _parse_relations(
    parsed: Dict[str, Any],
    entities: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Subject-predicate-object triples between entities already written.

    Both endpoints must be slots on this card: a relation to something the
    observation never named is not checkable against the frames.
    """
    slots = {str(e.get("slot") or "") for e in entities}
    out: List[Dict[str, Any]] = []
    seen = set()
    for row in parsed.get("relations") or []:
        if not isinstance(row, dict):
            continue
        subj = str(row.get("subject") or "").strip()
        obj = str(row.get("object") or "").strip()
        pred = re.sub(r"\s+", " ", str(row.get("predicate") or "").strip()).rstrip(".")
        if subj not in slots or obj not in slots or subj == obj:
            continue
        if not pred or len(pred.split()) > MAX_ROLE_WORDS:
            continue
        if has_clock(pred):
            continue
        key = (subj, pred.lower(), obj)
        if key in seen:
            continue
        seen.add(key)
        out.append({"subject": subj, "predicate": pred, "object": obj})
        if len(out) >= MAX_RELATIONS_PER_CARD:
            break
    return out


def _about_slot(
    question: str,
    about: str,
    entities: Sequence[Dict[str, Any]],
) -> str:
    slots = {e["slot"] for e in entities}
    if about in slots:
        return about
    q = (question or "").lower()
    for ent in entities:
        name = (ent.get("name") or "").strip().lower()
        if name and name in q:
            return str(ent.get("slot") or "")
    return str(entities[0]["slot"]) if entities else about


def _fill_slot_names(question: str, entities: Sequence[Dict[str, Any]]) -> str:
    """Replace E1/E2 in the question with the entity name. Slot ids are not referring."""
    q = question
    ents = sorted(
        [e for e in entities if isinstance(e, dict)],
        key=lambda e: len(str(e.get("slot") or "")),
        reverse=True,
    )
    for ent in ents:
        slot = str(ent.get("slot") or "").strip()
        name = str(ent.get("name") or "").strip()
        if not slot or not name:
            continue
        q = re.sub(rf"\b{re.escape(slot)}\b", name, q, flags=re.I)
    return q


def _parse_one_fact(
    raw: Dict[str, Any],
    entities: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    question = str(raw.get("question") or "").strip()
    question = re.sub(r"\s+", " ", question).strip()
    question = _fill_slot_names(question, entities)
    if question and not question.endswith("?"):
        question += "?"
    if question:
        question = question[0].upper() + question[1:]
    answer = str(raw.get("answer") or "").strip().rstrip(".")
    about = str(raw.get("about") or "").strip()
    if not is_question(question) or not concrete_answer(answer):
        return {}
    if answer.lower().strip(" .") in GENERIC_ANSWERS:
        return {}
    if has_clock(question) or has_clock(answer):
        return {}
    if looks_like_overlay_question(question) or looks_like_frame_meta(question):
        return {}
    if looks_like_overlay_answer(answer):
        return {}
    if vague_question(question):
        return {}
    if answer_echoes_question(question, answer):
        return {}
    n = len(question.rstrip("?").split())
    if n < 5 or n > 36:
        return {}
    about = _about_slot(question, about, entities)
    if entities:
        ent = next((e for e in entities if e.get("slot") == about), entities[0])
        name = str(ent.get("name") or "").strip()
        if name and len(name) >= 3 and not mention_in_text(name, question):
            return {}
        if name and answer_restates_referring(answer, name):
            return {}
    return {
        "question": question,
        "answer": answer,
        "about": about,
    }


def _parse_facts(
    parsed: Dict[str, Any],
    entities: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    raw_rows: List[Any] = []
    if isinstance(parsed.get("facts"), list):
        raw_rows.extend(parsed.get("facts") or [])
    for key in ("qa", "fact"):
        row = parsed.get(key)
        if isinstance(row, dict):
            raw_rows.insert(0, row)
    out: List[Dict[str, Any]] = []
    for raw in raw_rows:
        fact = _parse_one_fact(raw, entities)
        if not fact:
            continue
        dup = False
        for prev in out:
            if (prev["question"].lower() == fact["question"].lower()
                    or (prev["answer"].lower() == fact["answer"].lower()
                        and prev["about"] == fact["about"])):
                dup = True
                break
        if dup:
            continue
        out.append(fact)
        if len(out) >= MAX_FACTS_PER_CARD:
            break
    return out


def observe_window(
    window: Dict[str, Any],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
) -> Dict[str, Any]:
    t0, t1 = float(window["t0"]), float(window["t1"])
    ts = uniform_timestamps(t0, t1, DRAFT_FRAMES)
    parts, ok = build_frame_parts(
        video_path, ts, cache_dir, video_uid,
        image_mode=image_mode,
        intro="Frames from this event.",
        labels=[f"[t={t:.1f}s]:" for t in ts],
        max_images=DRAFT_FRAMES,
    )
    parsed, raw, finish = client.chat_json(
        [
            {"role": "system", "content": OBSERVE_SYSTEM},
            {"role": "user", "content": parts + [{
                "type": "text",
                "text": OBSERVE_USER.format(
                    draft_id=window["draft_id"], t0=t0, t1=t1,
                    beat_hint=str(window.get("beat_hint") or "this stretch"),
                ),
            }]},
        ],
        max_tokens=OBSERVE_MAX_TOKENS,
    )
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    sentence = str(parsed.get("sentence") or "").strip()
    entities = _parse_entities(parsed)
    relations = _parse_relations(parsed, entities)
    scene = _parse_scene(parsed)
    facts = _parse_facts(parsed, entities)
    talking = json_bool(parsed, "talking_head", False)
    text_card = json_bool(parsed, "text_card", False)
    one_scene = json_bool(parsed, "one_scene", True)
    if looks_like_frame_meta(sentence) or looks_like_scene_cut(sentence):
        one_scene = False
    if any(looks_like_frame_meta(f.get("question") or "") for f in facts):
        one_scene = False
    supported = (
        bool(sentence)
        and confidence >= MIN_CARD_CONFIDENCE
        and len(ok) >= 4
        and not talking
        and one_scene
        and not text_card
        and bool(facts)
    )
    drop_reason = ""
    if not supported:
        if not sentence:
            drop_reason = "empty_sentence"
        elif len(ok) < 4:
            drop_reason = "too_few_frames"
        elif talking:
            drop_reason = "talking_head"
        elif text_card:
            drop_reason = "text_card"
        elif not one_scene:
            drop_reason = "multi_scene"
        elif confidence < MIN_CARD_CONFIDENCE:
            drop_reason = "low_confidence"
        elif not facts:
            drop_reason = "no_facts"
        else:
            drop_reason = "unknown"
    return {
        "draft_id": window["draft_id"],
        "window": [round(t0, 2), round(t1, 2)],
        "span": _clamp_span(parsed.get("span"), t0, t1),
        "sentence": sentence,
        "scene": scene,
        "entities": entities,
        "relations": relations,
        "facts": facts,
        "fact": facts[0] if facts else {},
        "talking_head": talking,
        "one_scene": one_scene,
        "text_card": text_card,
        "confidence": confidence,
        "supported": supported,
        "drop_reason": drop_reason,
        "n_frames": len(ok),
        "raw": raw,
        "finish": finish,
    }


def observe_video(
    windows: Sequence[Dict[str, Any]],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    workers: int,
) -> tuple:
    """Returns (kept_cards, all_windows). all_windows keeps drop_reason for
    windows that never became a card, so an all-empty video is debuggable
    instead of a silent black box."""
    raw: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [
            ex.submit(
                observe_window, window, video_path, client,
                cache_dir, video_uid, image_mode,
            )
            for window in windows
        ]
        for fut in as_completed(futs):
            raw.append(fut.result())
    raw.sort(key=lambda c: float(c["window"][0]))
    return _dedup_cards(raw), raw


def _dedup_cards(cards: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    n = 0
    for card in cards:
        if not card.get("supported"):
            continue
        sent = card.get("sentence") or ""
        dup = False
        for prev in kept:
            if content_overlap(sent, prev.get("sentence") or "") >= 0.72:
                if float(card.get("confidence") or 0) > float(prev.get("confidence") or 0):
                    kept[kept.index(prev)] = card
                dup = True
                break
        if not dup:
            kept.append(card)
    out = []
    for card in kept:
        n += 1
        row = dict(card)
        row["id"] = f"C{n:03d}"
        facts = []
        for i, fact in enumerate(card_facts(row), 1):
            facts.append(dict(fact, fid=f"{row['id']}-F{i}"))
        row["facts"] = facts
        row["fact"] = facts[0] if facts else {}
        out.append(row)
    return out


def refine_window(
    window: Dict[str, Any],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    max_tokens: int = OBSERVE_MAX_TOKENS,
) -> Dict[str, Any]:
    """Closer look at one coarse-event span. Span is locked to the chronicle."""
    t0, t1 = float(window["t0"]), float(window["t1"])
    n_frames = fine_frame_count(t0, t1)
    ts = uniform_timestamps(t0, t1, n_frames)
    parts, ok = build_frame_parts(
        video_path, ts, cache_dir, video_uid,
        image_mode=image_mode,
        intro="Frames from this event.",
        labels=[f"[t={t:.1f}s]:" for t in ts],
        max_side=MAX_SIDE,
        max_images=n_frames,
    )
    messages = [
        {"role": "system", "content": OBSERVE_SYSTEM},
        {"role": "user", "content": parts + [{
            "type": "text",
            "text": OBSERVE_USER.format(
                draft_id=window["draft_id"], t0=t0, t1=t1,
                beat_hint=str(window.get("beat_hint") or "this stretch"),
            ),
        }]},
    ]
    parsed, raw, finish = client.chat_json(messages, max_tokens=max_tokens)
    if not parsed.get("sentence") and not parsed.get("entities") and not parsed.get("facts"):
        nudge = list(messages)
        nudge.append({
            "role": "user",
            "content": (
                "The look was empty. Write who is in view and visible facts "
                "from THESE frames. JSON only."
            ),
        })
        parsed, raw, finish = client.chat_json(nudge, max_tokens=max_tokens)
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    sentence = str(parsed.get("sentence") or "").strip()
    entities = _parse_entities(parsed)
    relations = _parse_relations(parsed, entities)
    scene = _parse_scene(parsed)
    facts = _parse_facts(parsed, entities)
    talking = json_bool(parsed, "talking_head", False)
    text_card = json_bool(parsed, "text_card", False)
    one_scene = json_bool(parsed, "one_scene", True)
    if looks_like_frame_meta(sentence) or looks_like_scene_cut(sentence):
        one_scene = False
    if any(looks_like_frame_meta(f.get("question") or "") for f in facts):
        one_scene = False
    supported = (
        bool(sentence)
        and confidence >= MIN_CARD_CONFIDENCE
        and len(ok) >= 4
        and not talking
        and one_scene
        and not text_card
        and bool(facts)
    )
    drop_reason = ""
    if not supported:
        if not sentence:
            drop_reason = "empty_sentence"
        elif len(ok) < 4:
            drop_reason = "too_few_frames"
        elif talking:
            drop_reason = "talking_head"
        elif text_card:
            drop_reason = "text_card"
        elif not one_scene:
            drop_reason = "multi_scene"
        elif confidence < MIN_CARD_CONFIDENCE:
            drop_reason = "low_confidence"
        elif not facts:
            drop_reason = "no_facts"
        else:
            drop_reason = "unknown"
    span = [round(t0, 2), round(t1, 2)]
    return {
        "draft_id": window["draft_id"],
        "source_id": window.get("source_id") or "",
        "layer": "fine",
        "window": span,
        "span": span,
        "sentence": sentence,
        "scene": scene,
        "entities": entities,
        "relations": relations,
        "facts": facts,
        "fact": facts[0] if facts else {},
        "talking_head": talking,
        "one_scene": one_scene,
        "text_card": text_card,
        "confidence": confidence,
        "supported": supported,
        "drop_reason": drop_reason,
        "n_frames": len(ok),
        "n_fine_frames": len(ok),
        "raw": raw,
        "finish": finish,
        "observe_contract": FINE_CONTRACT,
    }


def clip_census_hint(card: Dict[str, Any]) -> str:
    """This span's chronicle census for the fine look, not a new naming pass."""
    lines: List[str] = []
    scene = str(card.get("scene") or "").strip()
    sent = str(card.get("sentence") or "").strip()
    if scene:
        lines.append(f"scene: {scene}")
    if sent:
        lines.append(f"sentence: {sent}")
    for ent in card.get("entities") or []:
        if not isinstance(ent, dict):
            continue
        name = str(ent.get("name") or "").strip()
        if not name:
            continue
        slot = str(ent.get("slot") or "").strip() or "E"
        kind = str(ent.get("kind") or "person").strip()
        role = str(ent.get("role") or "").strip()
        pid = str(ent.get("pid") or "").strip()
        head = f"{pid} {slot}".strip() if pid else slot
        lines.append(f"{head} {kind} | {name} | {role}")
    return "\n".join(lines) if lines else (sent or "this stretch")


def refine_events(
    coarse_cards: Sequence[Dict[str, Any]],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    workers: int,
    max_tokens: int = OBSERVE_MAX_TOKENS,
) -> tuple:
    """One dense look per coarse event. Returns (kept_fine_cards, all_raw).

    Span stays the chronicle partition. Empty facts drop the fine card only;
    the coarse event remains for logic/gist. No sentence-overlap merge.
    """
    windows = []
    for card in coarse_cards:
        span = card.get("span") or [card.get("t0"), card.get("t1")]
        windows.append({
            "draft_id": card.get("draft_id") or card.get("id") or "",
            "source_id": card.get("id") or "",
            "t0": float(span[0]),
            "t1": float(span[1]),
            "beat_hint": clip_census_hint(card),
        })
    raw: List[Dict[str, Any]] = []
    if not windows:
        return [], raw
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [
            ex.submit(
                refine_window, window, video_path, client,
                cache_dir, video_uid, image_mode, max_tokens,
            )
            for window in windows
        ]
        for fut in as_completed(futs):
            raw.append(fut.result())
    raw.sort(key=lambda c: float(c["window"][0]))
    kept: List[Dict[str, Any]] = []
    n = 0
    for card in raw:
        if not card.get("supported"):
            continue
        n += 1
        row = dict(card)
        row["id"] = f"F{n:03d}"
        row["layer"] = "fine"
        facts = []
        for i, fact in enumerate(card_facts(row), 1):
            facts.append(dict(fact, fid=f"{row['id']}-F{i}"))
        row["facts"] = facts
        row["fact"] = facts[0] if facts else {}
        kept.append(row)
    return kept, raw
