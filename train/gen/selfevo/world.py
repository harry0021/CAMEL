"""Index of observation cards. Retrieval only — not a four-layer ontology."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .config import MIN_LINK_CONFIDENCE, TEXT_PROBE_ROLLOUTS
from .llm import VLMClient, json_bool
from .prompts import CAUSE_SYSTEM, CAUSE_USER, LINK_SYSTEM, LINK_USER
from .text import (
    appearance_conflict,
    bare_name,
    content_overlap,
    distinctive_name_tokens,
    is_bare_kind_name,
    is_bodypart_head,
    is_bodypart_placeholder,
    is_generic_person_name,
    kind_stems,
    lacks_individuating_content,
    name_content,
    worn,
)
from .video import build_frame_parts, uniform_timestamps


_PID_RE = re.compile(r"^P(\d+)$", re.I)


def parse_pid(raw: Any) -> str:
    """Normalize a chronicle person id. Local E-slots are not ids."""
    s = str(raw or "").strip().upper()
    m = _PID_RE.match(s)
    if not m:
        return ""
    return f"P{int(m.group(1))}"


def entity_pid(ent: Dict[str, Any] | None) -> str:
    if not ent:
        return ""
    return str(ent.get("pid") or "").strip()


def same_pid(a: Dict[str, Any] | None, b: Dict[str, Any] | None) -> bool:
    pa, pb = entity_pid(a), entity_pid(b)
    return bool(pa) and pa == pb


def name_key(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def _can_hold_pid(ent: Dict[str, Any]) -> bool:
    name = str(ent.get("name") or "").strip()
    if not name:
        return False
    if is_generic_person_name(name) or is_bare_kind_name(name):
        return False
    if is_bodypart_placeholder(name) or is_bodypart_head(name):
        return False
    return True


def assign_persistent_ids(events: Sequence[Dict[str, Any]]) -> None:
    """Give chronicle entities global P-ids. Mutates in place.

    Exact same name string reuses that P. A model P is kept only if that
    number is still free. P1 already bound to someone else is not given
    to a new name — the model often restarts P1 on every event like a slot.
    """
    name_to_pid: Dict[str, str] = {}
    used: Set[str] = set()
    next_n = 1

    def alloc(preferred: str = "") -> str:
        nonlocal next_n
        if preferred and preferred not in used:
            used.add(preferred)
            n = int(preferred[1:])
            if n >= next_n:
                next_n = n + 1
            return preferred
        while True:
            pid = f"P{next_n}"
            next_n += 1
            if pid not in used:
                used.add(pid)
                return pid

    for ev in events:
        for ent in ev.get("entities") or []:
            if not isinstance(ent, dict):
                continue
            if not _can_hold_pid(ent):
                ent.pop("pid", None)
                continue
            key = name_key(str(ent.get("name") or ""))
            raw = parse_pid(ent.get("id") or ent.get("pid") or "")
            if key in name_to_pid:
                pid = name_to_pid[key]
            elif raw and raw not in used:
                pid = alloc(raw)
                name_to_pid[key] = pid
            else:
                pid = alloc()
                name_to_pid[key] = pid
            ent["pid"] = pid


def entity_by_slot(card: Dict[str, Any], slot: str) -> Dict[str, Any]:
    for ent in card.get("entities") or []:
        if ent.get("slot") == slot:
            return ent
    ents = list(card.get("entities") or [])
    return ents[0] if ents else {}


def card_facts(card: Dict[str, Any]) -> List[Dict[str, Any]]:
    """All checkable facts on a card. `facts` if present, else the primary `fact`."""
    rows: List[Dict[str, Any]] = []
    seen = set()
    for fact in list(card.get("facts") or []):
        if not isinstance(fact, dict):
            continue
        q = str(fact.get("question") or "").strip()
        if not q or q.lower() in seen:
            continue
        seen.add(q.lower())
        rows.append(fact)
    primary = card.get("fact") or {}
    if isinstance(primary, dict):
        q = str(primary.get("question") or "").strip()
        if q and q.lower() not in seen:
            rows.insert(0, primary)
    return rows


def same_kind_count(card: Dict[str, Any], kind: str) -> int:
    return sum(1 for e in card.get("entities") or [] if e.get("kind") == kind)


def likely_same(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Same kind, compatible appearance, and some shared name evidence. Not a type lexicon."""
    if not a or not b:
        return False
    if a.get("kind") != b.get("kind"):
        return False
    na, nb = a.get("name") or "", b.get("name") or ""
    if appearance_conflict(na, nb):
        return False
    if bare_name(na).lower() == bare_name(nb).lower():
        return True
    wa, wb = worn(na), worn(nb)
    if wa and wb:
        shared = False
        for item, colors_a in wa.items():
            if item not in wb:
                continue
            colors_b = wb[item]
            if not colors_a or not colors_b or (colors_a & colors_b):
                shared = True
                break
        if not shared:
            return False
        return True
    overlap = name_content(na) & name_content(nb)
    overlap -= kind_stems()
    if overlap:
        return True
    return lacks_individuating_content(na, nb)


def tracked_same(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Name-string identity. later / first / count walk P-ids, not this.
    """
    if not likely_same(a, b):
        return False
    na, nb = a.get("name") or "", b.get("name") or ""
    if bare_name(na).lower() == bare_name(nb).lower():
        return True
    wa, wb = worn(na), worn(nb)
    colored_a = {slot: colors for slot, colors in wa.items() if colors}
    colored_b = {slot: colors for slot, colors in wb.items() if colors}
    if colored_a and colored_b:
        for item, colors_a in colored_a.items():
            colors_b = colored_b.get(item)
            if colors_b and (colors_a & colors_b):
                return True
        return False
    if colored_a or colored_b:
        # One mention named a colored garment, the other did not. Hair or
        # a kind-stripped leftover must not weld two climbers.
        return False
    if distinctive_name_tokens(na) & distinctive_name_tokens(nb):
        return True
    return False


def role_hidden_in_late(role: str, late_sentence: str) -> bool:
    if not role:
        return False
    return content_overlap(role, late_sentence) < 0.5


def find_split_partners(
    cards: Sequence[Dict[str, Any]],
    answer_card: Dict[str, Any],
) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
    """(early_card, early_entity, late_entity) from the retrieval graph."""
    from .graph import reason_pairs
    return [
        (early, early_ent, late_ent)
        for early, late, early_ent, late_ent, _fact in reason_pairs(cards)
        if late["id"] == answer_card["id"]
    ]


def confirm_link(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
) -> Dict[str, Any]:
    early_ts = uniform_timestamps(float(early["span"][0]), float(early["span"][1]), 6)
    late_ts = uniform_timestamps(float(late["span"][0]), float(late["span"][1]), 6)
    parts, ok = build_frame_parts(
        video_path, early_ts + late_ts, cache_dir, video_uid,
        image_mode=image_mode,
        intro="Two clips. Decide if the mentions are the same individual.",
        labels=(
            [f"[EARLY t={t:.1f}s]:" for t in early_ts]
            + [f"[LATE t={t:.1f}s]:" for t in late_ts]
        ),
        max_images=12,
    )
    parsed, raw, finish = client.chat_json(
        [
            {"role": "system", "content": LINK_SYSTEM},
            {"role": "user", "content": parts + [{
                "type": "text",
                "text": LINK_USER.format(
                    early_name=early_ent.get("name") or "",
                    early_sentence=early.get("sentence") or "",
                    late_name=late_ent.get("name") or "",
                    late_sentence=late.get("sentence") or "",
                ),
            }]},
        ],
        max_tokens=256,
    )
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    same = json_bool(parsed, "same_individual", False)
    return {
        "same": bool(same and confidence >= MIN_LINK_CONFIDENCE and len(ok) >= 6),
        "confidence": confidence,
        "n_frames": len(ok),
        "raw": raw,
        "finish": finish,
    }


def _cause_blob(fact: Dict[str, Any] | None) -> str:
    fact = fact or {}
    ans = re.sub(r"\s+", " ", str(fact.get("answer") or "").strip())
    q = str(fact.get("question") or "").strip()
    if q and ans:
        return f"{q} {ans}"
    return ans


def confirm_cause(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    early_fact: Dict[str, Any],
    video_path: str,
    client: VLMClient | None,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    *,
    with_frames: bool = True,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    """Yes/no: is the early fact why the late action happens.

    VLM only filters the edge. It does not write the question or the motive.
    """
    empty = {
        "leads_to": False, "confidence": 0.0, "n_frames": 0,
        "raw": "", "finish": "",
    }
    if client is None:
        return empty
    late_role = re.sub(
        r"\s+", " ", str(late_ent.get("role") or "").strip(),
    ).rstrip(".")
    early_blob = _cause_blob(early_fact)
    if not early_blob or not late_role:
        return empty
    payload = dict(
        condition="EARLY and LATE frames" if with_frames else "text only, no frames",
        early_name=early_ent.get("name") or "",
        early_fact=early_blob,
        late_name=late_ent.get("name") or "",
        late_role=late_role,
    )
    n_frames = 0
    if with_frames:
        early_ts = uniform_timestamps(float(early["span"][0]), float(early["span"][1]), 6)
        late_ts = uniform_timestamps(float(late["span"][0]), float(late["span"][1]), 6)
        parts, ok = build_frame_parts(
            video_path, early_ts + late_ts, cache_dir, video_uid,
            image_mode=image_mode,
            intro="Two clips. Decide if the EARLY fact leads to the LATE action.",
            labels=(
                [f"[EARLY t={t:.1f}s]:" for t in early_ts]
                + [f"[LATE t={t:.1f}s]:" for t in late_ts]
            ),
            max_images=12,
        )
        n_frames = len(ok)
        user_content: Any = parts + [{"type": "text", "text": CAUSE_USER.format(**payload)}]
    else:
        user_content = CAUSE_USER.format(**payload)
    parsed, raw, finish = client.chat_json(
        [
            {"role": "system", "content": CAUSE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        max_tokens=256,
        temperature=temperature,
    )
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    leads = json_bool(parsed, "leads_to", False)
    if with_frames:
        leads = bool(leads and confidence >= MIN_LINK_CONFIDENCE and n_frames >= 6)
    return {
        "leads_to": leads,
        "confidence": confidence,
        "n_frames": n_frames,
        "raw": raw,
        "finish": finish,
    }


def cause_text_prior(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    early_fact: Dict[str, Any],
    video_path: str,
    client: VLMClient | None,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
) -> bool:
    """True if a majority of 0-frame rollouts already call this a cause."""
    if client is None:
        return True
    n = max(1, int(TEXT_PROBE_ROLLOUTS))
    temps = [0.0] + [0.8] * max(0, n - 1)
    hits = 0
    for temp in temps[:n]:
        row = confirm_cause(
            early, late, early_ent, late_ent, early_fact,
            video_path, client, cache_dir, video_uid, image_mode,
            with_frames=False, temperature=temp,
        )
        if row.get("leads_to"):
            hits += 1
    return hits * 2 >= n
