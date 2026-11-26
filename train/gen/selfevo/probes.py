"""Batch text / dense probes (one call per video) plus leftover per-question helpers."""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import (
    CLUE_FRAMES_PER_SPAN,
    DENSE_ANSWER_FRAMES,
    DENSE_ANSWER_ROLLOUTS,
    GENERIC_ANSWERS,
    PROBE_ROLLOUTS,
    TEXT_PROBE_ROLLOUTS,
)
from .llm import VLMClient, json_bool
from .prompts import (
    BATCH_GUESS_SYSTEM,
    BATCH_GUESS_USER,
    BATCH_OPEN_GUESS_SYSTEM,
    BATCH_OPEN_GUESS_USER,
    BATCH_PROBE_SYSTEM,
    BATCH_PROBE_USER,
    PROBE_SYSTEM,
    PROBE_USER,
)
from .text import answers_match, as_number
from .video import build_frame_parts, uniform_timestamps


def probe(
    question: str,
    condition: str,
    timestamps: Sequence[float],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    intro: str = "",
) -> Dict[str, Any]:
    ts = [float(t) for t in timestamps]
    if ts:
        parts, _ = build_frame_parts(
            video_path, ts, cache_dir, video_uid,
            image_mode=image_mode,
            intro=intro or f"Probe condition: {condition}.",
            labels=[f"[t={t:.1f}s]:" for t in ts],
            max_images=max(1, len(ts)),
        )
    else:
        parts = [{"type": "text", "text": "No frames. Question only."}]
    parsed, raw, finish = client.chat_json(
        [
            {"role": "system", "content": PROBE_SYSTEM},
            {"role": "user", "content": parts + [{
                "type": "text",
                "text": PROBE_USER.format(condition=condition, question=question),
            }]},
        ],
        max_tokens=256,
    )
    can = json_bool(parsed, "can_answer", False)
    guessed = str(parsed.get("answer") or "").strip()
    try:
        confidence = float(parsed.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "condition": condition,
        "can_answer": can,
        "answer": guessed,
        "confidence": confidence,
        "n_frames": len(ts),
        "raw": raw,
        "finish": finish,
    }


def _span_ts(span: Sequence[float], cap: int) -> List[float]:
    t0, t1 = float(span[0]), float(span[1])
    n = cap if (t1 - t0) >= 6 else max(4, cap // 2)
    return uniform_timestamps(t0, t1, n)


def _clue_ts(evidence: Sequence[Sequence[float]]) -> List[float]:
    spans = [sp for sp in evidence if sp and len(sp) >= 2]
    if not spans:
        return []
    per = max(4, CLUE_FRAMES_PER_SPAN)
    ts: List[float] = []
    for sp in spans:
        ts.extend(_span_ts(sp, per))
    ts = ts[: CLUE_FRAMES_PER_SPAN * max(1, len(spans))]
    return ts


def _order_key(text: str) -> str:
    blob = text or ""
    letters = re.findall(r"\b[A-E]\b", blob.upper())
    if letters:
        return ",".join(letters)
    return ",".join(re.findall(r"\b[1-7]\b", blob))


def _guess_letter(text: str, choices: Sequence[str]) -> str:
    raw = (text or "").strip()
    m = re.match(r"^\(?([A-Da-d])\)?(?:[.:)\s]|$)", raw)
    if m:
        return m.group(1).upper()
    for i, choice in enumerate(choices):
        if answers_match(raw, choice):
            return "ABCD"[i]
    return ""


def _majority_hit(got: Sequence[str], gold: str, rollouts: int) -> bool:
    """True only if most forced guesses landed on the gold letter."""
    letter = str(gold or "").strip().upper()[:1]
    if not letter:
        return False
    need = max(1, int(rollouts)) // 2 + 1
    return sum(1 for g in got if g == letter) >= need


def _majority_text_hit(
    got: Sequence[str],
    gold: str,
    family: str,
    rollouts: int,
) -> bool:
    """True if a majority of free-text guesses match the gold string."""
    need = max(1, int(rollouts)) // 2 + 1
    hits = 0
    for guessed in got:
        payload = {"can_answer": True, "answer": guessed}
        if _match_probe(payload, gold, family, None):
            hits += 1
    return hits >= need


def _match_probe(
    result: Dict[str, Any],
    claimed: str,
    family: str = "",
    choices: Sequence[str] | None = None,
) -> bool:
    if not result.get("can_answer"):
        return False
    guessed = str(result.get("answer") or "").strip()
    if not guessed:
        return False
    if choices:
        want = str(claimed or "").strip().upper()[:1]
        got = _guess_letter(guessed, choices)
        return bool(want) and got == want
    if family in {"order", "gist"}:
        got, want = _order_key(guessed), _order_key(claimed)
        return bool(want) and got == want
    if family == "count":
        ga, ca = as_number(guessed), as_number(claimed)
        if ga is not None and ga == ca:
            return True
        return answers_match(guessed, claimed)
    return answers_match(guessed, claimed)


def _competing(result: Dict[str, Any], claimed: str) -> bool:
    guessed = str(result.get("answer") or "").strip()
    if not guessed or guessed.lower() in GENERIC_ANSWERS:
        return False
    if answers_match(guessed, claimed):
        return False
    try:
        conf = float(result.get("confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    return bool(result.get("can_answer")) and conf >= 0.65


def learnability(
    task: Dict[str, Any],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
) -> Dict[str, Any]:
    rec = dict(task)
    q = rec.get("question") or ""
    claimed = rec.get("answer") or ""
    evidence = rec.get("evidence") or []
    family = rec.get("family") or ""

    text = probe(
        q, "text-only", [], video_path, client, cache_dir, video_uid, image_mode,
        intro="No video.",
    )
    text["match"] = _match_probe(text, claimed, family, rec.get("choices"))
    rec["text"] = text
    if text["match"]:
        rec["ok"] = False
        rec["reject_reason"] = "text_only_answerable"
        return rec

    clue_ts = _clue_ts(evidence)
    clues = [
        probe(
            q, "clue", clue_ts, video_path, client, cache_dir, video_uid, image_mode,
        )
        for _ in range(max(1, PROBE_ROLLOUTS))
    ]
    for row in clues:
        row["match"] = _match_probe(row, claimed, family, rec.get("choices"))
    rec["clue"] = {
        "rollouts": clues,
        "match": all(row["match"] for row in clues),
        "n_frames": len(clue_ts),
    }
    if not rec["clue"]["match"]:
        rec["ok"] = False
        rec["reject_reason"] = "clue_fail"
        return rec

    if "split_answer" in (rec.get("masks") or []) and len(evidence) >= 2:
        singles = []
        for sp in evidence:
            row = probe(
                q, "drop-span", _span_ts(sp, CLUE_FRAMES_PER_SPAN),
                video_path, client, cache_dir, video_uid, image_mode,
            )
            row["match"] = _match_probe(row, claimed, family, rec.get("choices"))
            singles.append(row)
        rec["drop"] = {"spans": singles}
        # Last span is the answer location (later action). Reject only if an
        # earlier span already yields that answer — the late clip was unused.
        if any(row["match"] for row in singles[:-1]):
            rec["ok"] = False
            rec["reject_reason"] = "mask_unused"
            return rec
    elif "split" in (rec.get("masks") or []) and len(evidence) >= 2:
        singles = []
        for sp in evidence:
            row = probe(
                q, "drop-span", _span_ts(sp, CLUE_FRAMES_PER_SPAN),
                video_path, client, cache_dir, video_uid, image_mode,
            )
            row["match"] = _match_probe(row, claimed, family, rec.get("choices"))
            singles.append(row)
        rec["drop"] = {"spans": singles}
        if any(row["match"] for row in singles):
            rec["ok"] = False
            rec["reject_reason"] = "mask_unused"
            return rec
        if "obfuscate" in (rec.get("masks") or []):
            if any(row.get("can_answer") for row in singles):
                rec["ok"] = False
                rec["reject_reason"] = "mask_unused"
                return rec
            if any(_competing(row, claimed) for row in singles):
                rec["ok"] = False
                rec["reject_reason"] = "competing_answer"
                return rec
    rec["ok"] = True
    rec["reject_reason"] = ""
    return rec


def filter_tasks(
    tasks: Sequence[Dict[str, Any]],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    workers: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [
            ex.submit(
                learnability, task, video_path, client, cache_dir,
                video_uid, image_mode,
            )
            for task in tasks
        ]
        for fut in as_completed(futs):
            out.append(fut.result())
    out.sort(key=lambda r: r.get("tid") or "")
    return out


def dense_answer(
    rec: Dict[str, Any],
    video_path: str,
    duration: float,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    n_frames: int = DENSE_ANSWER_FRAMES,
    rollouts: int = DENSE_ANSWER_ROLLOUTS,
) -> Dict[str, Any]:
    ts = uniform_timestamps(0.0, max(duration, 0.5), n_frames)
    claimed = rec.get("answer") or ""
    rows = [
        probe(
            rec.get("question") or "",
            "dense-48",
            ts,
            video_path,
            client,
            cache_dir,
            video_uid,
            image_mode,
            intro="Uniform frames covering the whole video.",
        )
        for _ in range(max(1, rollouts))
    ]
    for row in rows:
        row["match"] = (
            _match_probe(
                row, claimed, rec.get("family") or "", rec.get("choices"),
            )
            if row.get("can_answer") else False
        )
    answers = [str(row.get("answer") or "").strip().lower() for row in rows]
    rec = dict(rec)
    rec["dense"] = {
        "rollouts": rows,
        "match": all(row.get("match") for row in rows),
        "stable": len(set(answers)) == 1,
        "n_frames": n_frames,
        "answer": rows[-1].get("answer") or "",
    }
    rec["dense_correct"] = bool(rec["dense"]["match"])
    return rec


def dense_answer_batch(
    records: Sequence[Dict[str, Any]],
    video_path: str,
    duration: float,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    workers: int,
    n_frames: int = DENSE_ANSWER_FRAMES,
    rollouts: int = DENSE_ANSWER_ROLLOUTS,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [
            ex.submit(
                dense_answer, rec, video_path, duration, client, cache_dir,
                video_uid, image_mode, n_frames, rollouts,
            )
            for rec in records
        ]
        for fut in as_completed(futs):
            out.append(fut.result())
    out.sort(key=lambda r: r.get("tid") or "")
    return out


def _format_batch_questions(tasks: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for rec in tasks:
        tid = rec.get("tid") or ""
        q = rec.get("question") or ""
        lines.append(f"{tid}. {q}")
    return "\n\n".join(lines)


def _parse_batch_rows(
    parsed: Dict[str, Any],
    tasks: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    rows = parsed.get("answers") if isinstance(parsed, dict) else None
    if not isinstance(rows, list):
        rows = []
    by_tid: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        tid = str(row.get("tid") or "").strip()
        if tid:
            by_tid[tid] = row
    if not by_tid and len(rows) == len(tasks):
        for rec, row in zip(tasks, rows):
            if isinstance(row, dict):
                by_tid[str(rec.get("tid") or "")] = row
    return by_tid


def _probe_payload(row: Dict[str, Any] | None, n_frames: int) -> Dict[str, Any]:
    """Normalize one batch row. `parsed` records whether a row came back.

    Without this flag a missing tid is indistinguishable from an honest
    "I cannot answer", which silently turns a broken probe into a
    zero-rejection pass.
    """
    missing = row is None
    row = row or {}
    can = json_bool(row, "can_answer", False)
    guessed = str(row.get("answer") or "").strip()
    try:
        confidence = float(row.get("confidence") or 0.0)
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "can_answer": can,
        "answer": guessed,
        "confidence": confidence,
        "n_frames": n_frames,
        "parsed": not missing,
    }


def _batch_chat(
    tasks: Sequence[Dict[str, Any]],
    condition: str,
    timestamps: Sequence[float],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    intro: str,
    system: str = "",
    user_tmpl: str = "",
    temperature: float = 0.0,
) -> Dict[str, Dict[str, Any]]:
    ts = [float(t) for t in timestamps]
    if ts:
        parts, _ = build_frame_parts(
            video_path, ts, cache_dir, video_uid,
            image_mode=image_mode,
            intro=intro,
            labels=[f"[t={t:.1f}s]:" for t in ts],
            max_images=max(1, len(ts)),
        )
    else:
        parts = [{"type": "text", "text": "No frames. Question only."}]
    parsed, raw, finish = client.chat_json(
        [
            {"role": "system", "content": system or BATCH_PROBE_SYSTEM},
            {"role": "user", "content": parts + [{
                "type": "text",
                "text": (user_tmpl or BATCH_PROBE_USER).format(
                    condition=condition,
                    questions=_format_batch_questions(tasks),
                ),
            }]},
        ],
        max_tokens=2048,
        temperature=temperature,
    )
    by_tid = _parse_batch_rows(parsed, tasks)
    for row in by_tid.values():
        row["raw"] = raw
        row["finish"] = finish
    return by_tid


def batch_text_probe(
    tasks: Sequence[Dict[str, Any]],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    rollouts: int = TEXT_PROBE_ROLLOUTS,
) -> List[Dict[str, Any]]:
    """Forced-guess 0-frame probe. A question guessed right blind is a leak.

    The model is not allowed to abstain: an honest "I cannot see the video"
    hides exactly the shortcut this probe exists to find. Several rollouts
    are run and a question is rejected only if a majority land on the gold
    letter. One lucky sample is not a shortcut.
    """
    items = [dict(t) for t in tasks]
    if not items:
        return items
    mcq = [r for r in items if r.get("choices")]
    guesses: Dict[str, List[str]] = {}
    n_parsed = 0
    for i in range(max(1, rollouts)):
        if not mcq:
            break
        by_tid = _batch_chat(
            mcq, "text-only (no frames)", [], video_path, client, cache_dir,
            video_uid, image_mode, intro="No video.",
            system=BATCH_GUESS_SYSTEM, user_tmpl=BATCH_GUESS_USER,
            # Greedy first, then sample: at temperature 0 every extra
            # rollout returns the same letters and buys nothing.
            temperature=0.0 if i == 0 else 0.8,
        )
        for rec in mcq:
            tid = str(rec.get("tid") or "")
            row = by_tid.get(tid)
            if row is None:
                continue
            n_parsed += 1
            letter = str(row.get("answer") or "").strip().upper()[:1]
            if letter:
                guesses.setdefault(tid, []).append(letter)
    # Open-ended tasks cannot be scored by letter. Force a short-phrase
    # guess the same way as MCQ: no abstain. Majority match is a prior.
    open_ended = [r for r in items if not r.get("choices")]
    open_guesses: Dict[str, List[str]] = {}
    if open_ended:
        for i in range(max(1, rollouts)):
            by_tid = _batch_chat(
                open_ended, "text-only (no frames)", [], video_path, client,
                cache_dir, video_uid, image_mode, intro="No video.",
                system=BATCH_OPEN_GUESS_SYSTEM, user_tmpl=BATCH_OPEN_GUESS_USER,
                temperature=0.0 if i == 0 else 0.8,
            )
            for rec in open_ended:
                tid = str(rec.get("tid") or "")
                row = by_tid.get(tid)
                if row is None:
                    continue
                guessed = str(row.get("answer") or "").strip()
                if guessed:
                    open_guesses.setdefault(tid, []).append(guessed)
    out = []
    for rec in items:
        tid = str(rec.get("tid") or "")
        got = guesses.get(tid) or []
        gold = str(rec.get("answer") or "").strip().upper()[:1]
        hit = _majority_hit(got, gold, rollouts)
        rec["text"] = {
            "condition": "text-only",
            "guesses": got,
            "n_rollouts": max(1, rollouts),
            "answer": got[0] if got else "",
            "n_frames": 0,
            "parsed": bool(got),
            "match": hit,
        }
        if not rec.get("choices"):
            phrases = open_guesses.get(tid) or []
            claimed = rec.get("gold") or rec.get("answer") or ""
            hit_open = _majority_text_hit(
                phrases, claimed, rec.get("family") or "", rollouts,
            )
            rec["text"] = {
                "condition": "text-only",
                "guesses": phrases,
                "n_rollouts": max(1, rollouts),
                "answer": phrases[0] if phrases else "",
                "n_frames": 0,
                "parsed": bool(phrases),
                "match": hit_open,
            }
            if not phrases:
                rec["ok"] = False
                rec["reject_reason"] = "probe_unparsed"
            elif hit_open:
                rec["ok"] = False
                rec["reject_reason"] = "language_prior"
            else:
                rec["ok"] = True
                rec["reject_reason"] = ""
        elif not got:
            # Probe produced nothing for this tid. Do not silently accept.
            rec["ok"] = False
            rec["reject_reason"] = "probe_unparsed"
        elif hit:
            rec["ok"] = False
            rec["reject_reason"] = "language_prior"
        else:
            rec["ok"] = True
            rec["reject_reason"] = ""
        out.append(rec)
    return out


def batch_dense_probe(
    records: Sequence[Dict[str, Any]],
    video_path: str,
    duration: float,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    n_frames: int = DENSE_ANSWER_FRAMES,
) -> List[Dict[str, Any]]:
    """One 48-frame call for the whole video. Labels only; does not change ok."""
    items = [dict(r) for r in records]
    if not items:
        return items
    ts = uniform_timestamps(0.0, max(duration, 0.5), n_frames)
    by_tid = _batch_chat(
        items, "dense-48", ts, video_path, client, cache_dir,
        video_uid, image_mode,
        intro="Uniform frames covering the whole video.",
    )
    out = []
    for rec in items:
        payload = _probe_payload(
            by_tid.get(str(rec.get("tid") or "")), n_frames,
        )
        payload["condition"] = "dense-48"
        payload["match"] = _match_probe(
            payload,
            rec.get("answer") or "",
            rec.get("family") or "",
            rec.get("choices"),
        )
        rec["dense"] = {
            "rollouts": [payload],
            "match": bool(payload["match"]),
            "stable": True,
            "n_frames": n_frames,
            "answer": payload.get("answer") or "",
        }
        rec["dense_correct"] = bool(payload["match"])
        out.append(rec)
    return out
