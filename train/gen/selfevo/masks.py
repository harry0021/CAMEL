"""Sample questions from the fused event graph and the fine-card facts.

Logic / gist / change (order, first, later, count, gist, change) and
with / relation read the event graph. Detail reads per-event facts.
count is how many distinct same-class names sit in one span's frames, not
how many times a P reappears. Mixed leftover objects are not a class.
gist is a description MCQ, not a theme.
change is a later fact after the same P.
cause is F2: an early fact that leads to the later role, after a yes/no
edge filter. Temporal adjacency is not enough.
Families with no nodes are skipped. Cheap shape checks gate templates; a
later batched text probe drops language priors.
"""

from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import (
    COMPETE_MIN,
    GENERIC_ANSWERS,
    MAX_CAUSE_CHECKS,
    MAX_CAUSE_TASKS,
    MAX_CHANGE_TASKS,
    MAX_COUNT_TASKS,
    MAX_FIRST_TASKS,
    MAX_GIST_EVENTS,
    MAX_GIST_TASKS,
    MAX_IDENTITY_LINKS,
    MAX_LATER_TASKS,
    MAX_LOCAL_TASKS,
    MAX_ORDER_TASKS,
    MAX_SPLIT_LINKS,
    MAX_SPLIT_TASKS,
    MAX_RELATION_TASKS,
    MAX_WITH_TASKS,
    MIN_COUNT_EVENTS,
    MIN_ROLE_WORDS,
    MAX_ROLE_WORDS,
)
from .llm import VLMClient
from .graph import (
    causal_pairs,
    count_groups,
    cooccur_pairs,
    relation_triples,
    distinct_event_cards,
    event_phrase,
    first_pairs,
    fuse_event_cards,
    later_pairs,
    order_groups,
    reason_pairs,
)
from .text import (
    answer_echoes_question,
    answer_restates_referring,
    answers_match,
    bare_name,
    concrete_answer,
    content_overlap,
    content_tokens,
    has_clock,
    has_graph_id,
    individuating_tokens,
    is_bare_kind_name,
    is_generic_person_name,
    kind_of,
    is_question,
    kind_stems,
    lock_phrase,
    looks_like_overlay_answer,
    looks_like_overlay_question,
    looks_like_role,
    mention_in_text,
    mention_regex,
    referring_forms,
    surface_forms,
    vague_question,
    words,
)
from .world import (
    card_facts,
    cause_text_prior,
    confirm_cause,
    confirm_link,
    entity_by_slot,
    entity_pid,
    same_kind_count,
)


def normalize_question(text: str) -> str:
    q = re.sub(r"\s+", " ", (text or "").strip())
    if not q:
        return ""
    if not q.endswith("?"):
        q += "?"
    return q[0].upper() + q[1:]


def obfuscate(question: str, mention: str, role: str) -> str:
    """Replace the entity mention with a role phrase. Do not wrap a When-template."""
    if not looks_like_role(role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return ""
    lock = lock_phrase(role)
    if not lock:
        return ""
    q = normalize_question(question)
    if not q:
        return ""
    for form in referring_forms(mention):
        if len(form) < 3:
            continue
        pat = mention_regex(form)
        if not pat:
            continue
        rgx = re.compile(pat, re.I)
        if rgx.search(q):
            return normalize_question(rgx.sub(lock, q, count=1))
    return ""


def _cheap_ok(
    question: str,
    answer: str,
    *,
    max_words: int = 36,
    allow_answer_in_question: bool = False,
) -> str:
    q = (question or "").strip()
    a = (answer or "").strip()
    if not is_question(q):
        return "not_question"
    if vague_question(q):
        return "vague_question"
    n = len(q.rstrip("?").split())
    if n < 5 or n > max_words:
        return "bad_length"
    if has_clock(q) or has_graph_id(q):
        return "leak"
    if not a or a.lower().strip(" .") in GENERIC_ANSWERS or not concrete_answer(a):
        return "bad_answer"
    if not allow_answer_in_question:
        if a.lower() in q.lower():
            return "answer_in_question"
        if answer_echoes_question(q, a):
            return "answer_echoes_question"
    return ""


def _with_metrics(task: Dict[str, Any], n_competitors: int = 0) -> Dict[str, Any]:
    """Difficulty from evidence, not a per-family constant."""
    evidence = task.get("evidence") or []
    n_ev = len(evidence)
    span = 0.0
    if evidence:
        t0 = min(float(sp[0]) for sp in evidence if sp)
        t1 = max(float(sp[1]) for sp in evidence if sp)
        span = round(t1 - t0, 2)
    task["n_evidence"] = n_ev
    task["time_span"] = span
    task["n_competitors"] = int(n_competitors)
    if task.get("family") == "reason":
        task["difficulty"] = "L4"
        return task
    score = n_ev
    if span >= 40:
        score += 1
    if int(n_competitors) >= 2:
        score += 1
    if score <= 1:
        task["difficulty"] = "L1"
    elif score <= 3:
        task["difficulty"] = "L2"
    else:
        task["difficulty"] = "L3"
    return task


_BARE_PARTY_RE = re.compile(
    r"\b(?:to|with|at|for|from|of|held by|carried by)\s+the\s+"
    r"(person|people|man|men|woman|women|guy|girl|boy|lady|baby|child|kid)\b"
    r"(?!\s+(?:in|with|wearing|holding|at|on|near|by|of))",
    re.I,
)


def _unlocked_second_party(question: str, locked_name: str) -> bool:
    """A second, unlocked person referenced by the question.

    Only fires when the bare mention is not the entity already locked, so
    "what is the woman in red holding?" stays valid while "... doing to the
    woman?" (two candidate women on the card) does not.
    """
    m = _BARE_PARTY_RE.search(question or "")
    if not m:
        return False
    head = m.group(1).lower()
    return head not in {w.lower() for w in words(locked_name)}


def _local_task(
    card: Dict[str, Any],
    fact: Dict[str, Any] | None = None,
    compete_card: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    fact = fact or (card.get("fact") or {})
    ent = entity_by_slot(card, fact.get("about") or "")
    kind = ent.get("kind") or "person"
    pool = compete_card if compete_card and (compete_card.get("entities") or []) else card
    compete = same_kind_count(pool, kind) >= COMPETE_MIN
    question = normalize_question(fact.get("question") or "")
    answer = fact.get("answer") or ""
    reason = _cheap_ok(question, answer)
    if reason:
        return {}
    if looks_like_overlay_question(question) or looks_like_overlay_answer(answer):
        return {}
    name = str(ent.get("name") or "")
    if name and answer_restates_referring(answer, name):
        return {}
    if compete:
        distinctive = individuating_tokens(name) - kind_stems()
        qset = set(content_tokens(question))
        if not distinctive or not (distinctive & qset):
            return {}
        # The lock must cover what is ASKED, not merely appear somewhere in
        # the stem. "What is the bald man in beige jacket doing to the
        # woman?" locks the actor but leaves the asked entity unlocked.
        if _unlocked_second_party(question, name):
            return {}
    role = str(ent.get("role") or "")
    if role and looks_like_role(answer, 1, 12) and (
        content_overlap(answer, role) >= 0.5 or answers_match(answer, role)
    ):
        return {}
    n_comp = same_kind_count(pool, kind) if compete else 0
    return _with_metrics({
        "tid": "",
        "kind": "local",
        "family": "detail",
        "masks": ["compete"] if compete else [],
        "card_id": card["id"],
        "lock_card_id": "",
        "evidence": [list(card["span"])],
        "question": question,
        "answer": answer,
        "entity": ent.get("name") or "",
        "fact_id": fact.get("fid") or "",
        "confidence": float(card.get("confidence") or 0.0),
    }, n_competitors=n_comp)


def _mention_still_in(question: str, mention: str) -> bool:
    q = question or ""
    for form in surface_forms(mention):
        if len(form) < 3:
            continue
        pat = mention_regex(form)
        if not pat:
            continue
        if re.search(pat, q, re.I):
            return True
    return False


def _split_task(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    fact: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    fact = fact or (late.get("fact") or {})
    mention = late_ent.get("name") or early_ent.get("name") or ""
    question = obfuscate(
        fact.get("question") or "",
        mention,
        early_ent.get("role") or "",
    )
    reason = _cheap_ok(question, fact.get("answer") or "")
    if reason:
        return {}
    if mention and _mention_still_in(question, mention):
        return {}
    return _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "reason",
        "masks": ["obfuscate", "split"],
        "card_id": late["id"],
        "lock_card_id": early["id"],
        "evidence": [list(early["span"]), list(late["span"])],
        "question": question,
        "answer": fact.get("answer") or "",
        "entity": early_ent.get("name") or "",
        "fact_id": fact.get("fid") or "",
        "confidence": min(
            float(early.get("confidence") or 0.0),
            float(late.get("confidence") or 0.0),
        ),
    })


def _stable_perm(key: str, n: int) -> List[int]:
    """Seeded shuffle. Identity is allowed; same key always yields the same order."""
    idx = list(range(max(0, n)))
    if n <= 1:
        return idx
    seed = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(idx)
    return idx


_LETTERS = "ABCD"


def _bake_mcq(task: Dict[str, Any], gold: str, distractors: Sequence[str]) -> Dict[str, Any]:
    """Attach 4-way options here because choices.py is not writable."""
    dist = [d for d in distractors if d and d != gold]
    if len(dist) < 3 or not gold:
        return {}
    options = [gold] + dist[:3]
    key = f"mcq|{task.get('family')}|{gold}"
    perm = _stable_perm(key, 4)
    shuffled = [options[i] for i in perm]
    q = (task.get("question") or "").rstrip()
    if not re.search(r"\boptions\s*:", q, re.I):
        lines = [q, "Options:"]
        for i, c in enumerate(shuffled):
            lines.append(f"{_LETTERS[i]}. {c}")
        q = "\n".join(lines)
    task["choices"] = shuffled
    task["gold"] = gold
    task["answer"] = _LETTERS[shuffled.index(gold)]
    task["question"] = q
    return task


def _order_task(group: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cards = list(group)
    if len(cards) < 3:
        return {}
    timed = sorted(cards, key=lambda c: float(c["span"][0]))
    phrases = [event_phrase(c) for c in timed]
    if any(len(p.split()) < 4 for p in phrases):
        return {}
    key = "|".join(c["id"] for c in timed)
    perm = _stable_perm(key, len(timed))
    lines = [f"{k + 1}. {phrases[perm[k]]}" for k in range(len(timed))]
    id_to_num = {timed[perm[k]]["id"]: str(k + 1) for k in range(len(timed))}
    answer = ", ".join(id_to_num[c["id"]] for c in timed)
    question = normalize_question(
        "What is the correct order of these events: " + " ".join(lines)
    )
    reason = _cheap_ok(
        question, answer, max_words=120, allow_answer_in_question=True,
    )
    if reason:
        return {}
    conf = min(float(c.get("confidence") or 0.0) for c in timed)
    return _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "order",
        "masks": ["split"],
        "card_id": timed[-1]["id"],
        "lock_card_id": timed[0]["id"],
        "evidence": [list(c["span"]) for c in timed],
        "question": question,
        "answer": answer,
        "entity": "",
        "fact_id": "",
        "event_ids": [c["id"] for c in timed],
        "confidence": conf,
    })


def _gist_clause(card: Dict[str, Any]) -> str:
    phrase = event_phrase(card)
    scene = re.sub(r"\s+", " ", str(card.get("scene") or "").strip()).rstrip(".")
    if scene and scene.lower() not in phrase.lower():
        return f"{phrase} at the {scene}"
    return phrase


def _join_then(parts: Sequence[str]) -> str:
    body = ", then ".join(re.sub(r"\s+", " ", p).strip().rstrip(".") for p in parts if p)
    if not body:
        return ""
    return body[0].upper() + body[1:] + "."


def _replace_once(text: str, old: str, new: str) -> str:
    src = (old or "").strip()
    dst = (new or "").strip()
    if not src or not dst or src.lower() == dst.lower():
        return ""
    pat = mention_regex(src) or re.escape(src)
    rgx = re.compile(pat, re.I)
    if not rgx.search(text or ""):
        return ""
    out = rgx.sub(dst, text, count=1)
    return out if out != text else ""


def _swap_terms(text: str, a: str, b: str) -> str:
    src = text or ""
    left = (a or "").strip()
    right = (b or "").strip()
    if not src or not left or not right or left.lower() == right.lower():
        return ""
    token = "\0"
    pat_a = mention_regex(left) or re.escape(left)
    pat_b = mention_regex(right) or re.escape(right)
    rec = re.sub(pat_a, token, src, flags=re.I)
    rec = re.sub(pat_b, left, rec, flags=re.I)
    rec = rec.replace(token, right)
    return rec if rec != src else ""


def _actor_mentions(card: Dict[str, Any]) -> List[str]:
    """People and animals only. Objects as subjects make gist ungrammatical."""
    out: List[str] = []
    for ent in card.get("entities") or []:
        name = bare_name(ent.get("name") or "")
        if (
            not name
            or is_bare_kind_name(name)
            or is_generic_person_name(name)
        ):
            continue
        kind = (str(ent.get("kind") or "") or kind_of(name)).lower()
        if kind not in {"person", "animal"}:
            continue
        out.append(name)
    return out


def _gist_corruptions(
    timed: Sequence[Dict[str, Any]],
    gold: str,
    all_cards: Sequence[Dict[str, Any]],
) -> List[str]:
    """Three locally fluent wrong descriptions. Prefer swap-person / swap
    scene over reordering, so 0-frame cannot pick 'the chronological one'.
    """
    timed_ids = {str(c.get("id") or "") for c in timed}
    used_names: List[str] = []
    used_scenes: List[str] = []
    for card in timed:
        for name in _actor_mentions(card):
            if name.lower() not in {n.lower() for n in used_names}:
                used_names.append(name)
        scene = re.sub(r"\s+", " ", str(card.get("scene") or "").strip()).rstrip(".")
        if scene and scene.lower() not in {s.lower() for s in used_scenes}:
            used_scenes.append(scene)
    outsiders: List[str] = []
    other_scenes: List[str] = []
    for card in all_cards:
        if str(card.get("id") or "") in timed_ids:
            continue
        for name in _actor_mentions(card):
            if name.lower() not in {n.lower() for n in used_names + outsiders}:
                outsiders.append(name)
        scene = re.sub(r"\s+", " ", str(card.get("scene") or "").strip()).rstrip(".")
        if scene and scene.lower() not in {s.lower() for s in used_scenes + other_scenes}:
            other_scenes.append(scene)
    cands: List[str] = []
    seen = {gold}
    def _add(rec: str) -> None:
        blob = (rec or "").strip()
        if blob and blob not in seen:
            seen.add(blob)
            cands.append(blob)

    if len(used_names) >= 2:
        _add(_swap_terms(gold, used_names[0], used_names[-1]))
        if len(used_names) >= 3:
            _add(_swap_terms(gold, used_names[0], used_names[1]))
            _add(_swap_terms(gold, used_names[1], used_names[-1]))
    if len(used_scenes) >= 2:
        _add(_swap_terms(gold, used_scenes[0], used_scenes[-1]))
        if len(used_scenes) >= 3:
            _add(_swap_terms(gold, used_scenes[0], used_scenes[1]))
    if used_names and outsiders:
        _add(_replace_once(gold, used_names[0], outsiders[0]))
        if len(used_names) >= 2 and len(outsiders) >= 1:
            _add(_replace_once(gold, used_names[-1], outsiders[0]))
    if used_scenes and other_scenes:
        _add(_replace_once(gold, used_scenes[0], other_scenes[0]))
        if len(other_scenes) >= 2:
            _add(_replace_once(gold, used_scenes[0], other_scenes[1]))
    return cands[:3]


def _gist_task(cards: Sequence[Dict[str, Any]], max_n: int = MAX_GIST_EVENTS) -> Dict[str, Any]:
    """Which of four graph-derived descriptions matches the video.

    Not a theme sentence. Gold is the true timeline blurb; distractors
    swap a person or a setting already written on other cards.
    """
    seq = distinct_event_cards(cards)
    if len(seq) < 3:
        return {}
    extra = [seq[0], seq[len(seq) // 2], seq[-1]]
    if len({str(c.get("id") or "") for c in extra}) < 3:
        extra = seq[:3]
    timed = sorted(extra, key=lambda c: float(c["span"][0]))
    clauses = [_gist_clause(c) for c in timed]
    if any(len(p.split()) < 4 for p in clauses):
        return {}
    gold = _join_then(clauses)
    if not gold:
        return {}
    corrupts = _gist_corruptions(timed, gold, cards)
    if len(corrupts) < 3:
        return {}
    question = normalize_question("Which of these describes this video?")
    conf = min(float(c.get("confidence") or 0.0) for c in timed)
    task = _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "gist",
        "masks": [],
        "card_id": timed[-1]["id"],
        "lock_card_id": timed[0]["id"],
        "evidence": [list(c["span"]) for c in timed],
        "question": question,
        "answer": gold,
        "entity": "",
        "fact_id": "",
        "event_ids": [c["id"] for c in timed],
        "must_distractors": corrupts,
        "confidence": conf,
    })
    return _bake_mcq(task, gold, corrupts)


def _first_task(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
) -> Dict[str, Any]:
    a = bare_name(early_ent.get("name") or "")
    b = bare_name(late_ent.get("name") or "")
    if not a or not b or a.lower() == b.lower():
        return {}
    if is_generic_person_name(a) or is_generic_person_name(b):
        return {}
    kind = (early_ent.get("kind") or "person").lower()
    # The candidates are NOT named in the stem. Naming them made the gold the
    # only option echoed by the question, so text alignment alone solved it.
    # All four options are real entities; the gold is the earliest of them.
    if kind == "person":
        question = "Who out of these options is shown first?"
    else:
        question = "Which of these options appears first?"
    question = normalize_question(question)
    answer = a
    reason = _cheap_ok(
        question, answer, max_words=40, allow_answer_in_question=True,
    )
    if reason:
        return {}
    return _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "first",
        "masks": ["split"],
        "card_id": late["id"],
        "lock_card_id": early["id"],
        "evidence": [list(early["span"]), list(late["span"])],
        "question": question,
        "answer": answer,
        # Must be offered as a distractor: it is the other half of the pair
        # the retrieval graph actually verified as later than the gold.
        "must_distractors": [b],
        "first_kind": kind,
        "gold_debut": float(early["span"][0]),
        "entity": early_ent.get("name") or "",
        "fact_id": "",
        "confidence": min(
            float(early.get("confidence") or 0.0),
            float(late.get("confidence") or 0.0),
        ),
    }, n_competitors=1)


def _later_task(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
) -> Dict[str, Any]:
    name = bare_name(early_ent.get("name") or "")
    early_role = re.sub(r"\s+", " ", str(early_ent.get("role") or "").strip()).rstrip(".")
    late_role = re.sub(r"\s+", " ", str(late_ent.get("role") or "").strip()).rstrip(".")
    if not name or not early_role or not late_role:
        return {}
    if not looks_like_role(early_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return {}
    if not looks_like_role(late_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return {}
    kind = (early_ent.get("kind") or "person").lower()
    if kind == "person":
        question = f"After the {name} {early_role}, what do they do next?"
    else:
        question = f"After the {name} {early_role}, what happens to it next?"
    question = normalize_question(question)
    reason = _cheap_ok(question, late_role, max_words=40)
    if reason:
        return {}
    return _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "later",
        "masks": ["split_answer"],
        "card_id": late["id"],
        "lock_card_id": early["id"],
        "evidence": [list(early["span"]), list(late["span"])],
        "question": question,
        "answer": late_role,
        "entity": early_ent.get("name") or "",
        "fact_id": "",
        "confidence": min(
            float(early.get("confidence") or 0.0),
            float(late.get("confidence") or 0.0),
        ),
    })


def _count_task(card: Dict[str, Any], label: str, n: int) -> Dict[str, Any]:
    if n < MIN_COUNT_EVENTS:
        return {}
    shown = str(label or "").strip()
    if not shown:
        return {}
    scene = re.sub(r"\s+", " ", str(card.get("scene") or "").strip()).rstrip(".")
    if scene:
        question = normalize_question(f"How many {shown} are shown at the {scene}?")
    else:
        question = normalize_question(f"How many {shown} are shown?")
    answer = str(n)
    reason = _cheap_ok(question, answer, max_words=30)
    if reason:
        return {}
    conf = float(card.get("confidence") or 0.0)
    pool = []
    for d in (n - 2, n - 1, n + 1, n + 2):
        if d >= 1 and d != n and str(d) not in pool:
            pool.append(str(d))
    key = f"count|{shown}|{n}|{card.get('id')}"
    order = _stable_perm(key, len(pool))
    dist = [pool[i] for i in order[:3]]
    task = _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "count",
        "masks": ["split"],
        "card_id": card["id"],
        "lock_card_id": card["id"],
        "evidence": [list(card["span"])],
        "question": question,
        "answer": answer,
        "entity": shown,
        "fact_id": "",
        "event_ids": [card["id"]],
        "confidence": conf,
    })
    return _bake_mcq(task, answer, dist)


def _facts_about_entity(
    card: Dict[str, Any],
    ent: Dict[str, Any],
) -> List[Dict[str, Any]]:
    slot = str(ent.get("slot") or "")
    pid = entity_pid(ent)
    out: List[Dict[str, Any]] = []
    for fact in card_facts(card):
        about = str(fact.get("about") or "")
        if about and slot and about == slot:
            out.append(fact)
            continue
        other = entity_by_slot(card, about) if about else {}
        if pid and entity_pid(other) == pid:
            out.append(fact)
    return out


def _change_task(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    fine_by_src: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Same P, later a written fact rather than the later role (F1 / SAA)."""
    name = bare_name(early_ent.get("name") or "")
    early_role = re.sub(r"\s+", " ", str(early_ent.get("role") or "").strip()).rstrip(".")
    late_role = re.sub(r"\s+", " ", str(late_ent.get("role") or "").strip()).rstrip(".")
    if not name or not early_role:
        return {}
    if not looks_like_role(early_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return {}
    look = fine_by_src.get(str(late.get("id") or "")) or late
    facts = _facts_about_entity(look, late_ent)
    if not facts:
        facts = _facts_about_entity(late, late_ent)
    picked: Dict[str, Any] = {}
    for fact in facts:
        ans = re.sub(r"\s+", " ", str(fact.get("answer") or "").strip())
        fq = str(fact.get("question") or "").strip()
        if not ans or not fq:
            continue
        if looks_like_overlay_question(fq) or looks_like_overlay_answer(ans):
            continue
        if content_overlap(ans, early_role) >= 0.5:
            continue
        if late_role and content_overlap(ans, late_role) >= 0.5:
            continue
        if fq.lower().startswith("after "):
            continue
        if re.search(r"\b(name|named|called)\b", fq, re.I):
            continue
        if re.search(r"\bwhat (is|was|does|did)\b.+\b(doing|do)\b", fq, re.I):
            continue
        picked = fact
        break
    if not picked:
        return {}
    fq = str(picked.get("question") or "").strip()
    if fq.endswith("?"):
        fq = fq[:-1]
    tail = fq[0].lower() + fq[1:] if fq else ""
    if not tail:
        return {}
    question = normalize_question(f"After the {name} {early_role}, {tail}?")
    answer = str(picked.get("answer") or "").strip()
    reason = _cheap_ok(question, answer, max_words=48)
    if reason:
        return {}
    return _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "change",
        "masks": ["split_answer"],
        "card_id": late["id"],
        "lock_card_id": early["id"],
        "evidence": [list(early["span"]), list(late["span"])],
        "question": question,
        "answer": answer,
        "entity": early_ent.get("name") or "",
        "fact_id": picked.get("fid") or "",
        "confidence": min(
            float(early.get("confidence") or 0.0),
            float(late.get("confidence") or 0.0),
        ),
    })


def _fact_answer_pool(cards: Sequence[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    seen = set()
    for card in cards or []:
        for fact in card_facts(card):
            ans = re.sub(r"\s+", " ", str(fact.get("answer") or "").strip())
            if not ans:
                continue
            key = ans.lower()
            if key in seen:
                continue
            if looks_like_overlay_answer(ans):
                continue
            seen.add(key)
            out.append(ans)
    return out


def _cause_task(
    early: Dict[str, Any],
    late: Dict[str, Any],
    early_ent: Dict[str, Any],
    late_ent: Dict[str, Any],
    fact: Dict[str, Any],
    pool_cards: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """What leads to the later action. Gold is the early fact (F2)."""
    name = bare_name(early_ent.get("name") or "")
    late_role = re.sub(r"\s+", " ", str(late_ent.get("role") or "").strip()).rstrip(".")
    gold = re.sub(r"\s+", " ", str(fact.get("answer") or "").strip())
    if not name or not late_role or not gold:
        return {}
    if not looks_like_role(late_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return {}
    question = normalize_question(f"What leads to the {name} {late_role}?")
    reason = _cheap_ok(question, gold, max_words=48)
    if reason:
        return {}
    stem = question.lower()
    dist: List[str] = []
    for ans in _fact_answer_pool(pool_cards):
        if answers_match(ans, gold):
            continue
        if ans.lower() in stem:
            continue
        if content_overlap(ans, late_role) >= 0.5:
            continue
        dist.append(ans)
        if len(dist) >= 3:
            break
    if len(dist) < 3:
        return {}
    task = _with_metrics({
        "tid": "",
        "kind": "split",
        "family": "cause",
        "masks": ["split_answer"],
        "card_id": late["id"],
        "lock_card_id": early["id"],
        "evidence": [list(early["span"]), list(late["span"])],
        "question": question,
        "answer": gold,
        "entity": early_ent.get("name") or "",
        "fact_id": fact.get("fid") or "",
        "confidence": min(
            float(early.get("confidence") or 0.0),
            float(late.get("confidence") or 0.0),
        ),
    })
    return _bake_mcq(task, gold, dist)


def _with_task(
    card: Dict[str, Any],
    left: Dict[str, Any],
    right: Dict[str, Any],
) -> Dict[str, Any]:
    a = bare_name(left.get("name") or "")
    b = bare_name(right.get("name") or "")
    if not a or not b or a.lower() == b.lower():
        return {}
    ka = (left.get("kind") or "").lower()
    kb = (right.get("kind") or "").lower()
    # "in this stretch" is not an anchor: the solver sees uniform frames from
    # the WHOLE video and cannot know which stretch is meant, so the same
    # pair recurring in several events made the question unanswerable
    # (dense-48 scored 1/29, below the 25% random floor). Anchor on what the
    # observer already wrote for THIS card: the anchor entity's own action,
    # falling back to the scene label.
    anchor_role = str(left.get("role") or "").strip().rstrip(".")
    if not looks_like_role(anchor_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        anchor_role = ""
    anchor_name = a
    scene = str(card.get("scene") or "").strip().rstrip(".")
    if mention_in_text(a, scene) or mention_in_text(b, scene):
        # "bunk beds at the wooden room with bunk beds" names the answer.
        scene = ""
    if ka == "person" and kb == "person":
        head, answer = f"Who is with {_the(a)}", b
    elif ka == "person":
        head, answer = f"What is with {_the(a)}", b
    elif kb == "person":
        anchor_role = str(right.get("role") or "").strip().rstrip(".")
        if not looks_like_role(anchor_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
            anchor_role = ""
        anchor_name = b
        head, answer = f"What is with {_the(b)}", a
    else:
        head, answer = f"What is with {_the(a)}", b
    # Prefer the scene: it anchors WHERE without repeating the mention.
    if scene:
        question = f"{head} at the {scene}?"
    elif anchor_role:
        # Roles are written third-person singular ("wakes up"), so an "-ing"
        # rewrite is not safe; repeat the mention to keep the verb agreeing.
        question = f"{head} when {_the(anchor_name)} {anchor_role}?"
    else:
        # No usable anchor on this card: an unanchored co-occurrence question
        # has no unique answer across the video. Drop rather than ship it.
        return {}
    question = normalize_question(question)
    reason = _cheap_ok(question, answer, max_words=36)
    if reason:
        return {}
    n_comp = max(0, len(card.get("entities") or []) - 1)
    return _with_metrics({
        "tid": "",
        "kind": "local",
        "family": "with",
        "masks": [],
        "card_id": card["id"],
        "lock_card_id": card["id"],
        "evidence": [list(card["span"])],
        "question": question,
        "answer": answer,
        "entity": a,
        "fact_id": "",
        "confidence": float(card.get("confidence") or 0.0),
    }, n_competitors=n_comp)


_PROPER_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$")


def _the(name: str) -> str:
    """Article unless the mention is a proper name ("Arthur", not "the Arthur")."""
    n = (name or "").strip()
    if not n:
        return n
    if _PROPER_RE.match(n):
        return n
    return f"the {n}"


def _relation_task(
    card: Dict[str, Any],
    subj: Dict[str, Any],
    obj: Dict[str, Any],
    predicate: str,
) -> Dict[str, Any]:
    """What did A do to B. Reads an acts_on edge, the only semantic edge.

    cooccur says two entities share a card and before says one card precedes
    another; neither can express an interaction. This family exists so the
    richer observation (relations written per clip) turns into a question
    instead of sitting unused in the graph.
    """
    a = bare_name(subj.get("name") or "")
    b = bare_name(obj.get("name") or "")
    pred = re.sub(r"\s+", " ", str(predicate or "").strip()).rstrip(".")
    if not a or not b or not pred:
        return {}
    if a.lower() == b.lower():
        return {}
    if not looks_like_role(pred, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
        return {}
    question = normalize_question(
        f"What does {_the(a)} do with {_the(b)}?"
    )
    reason = _cheap_ok(question, pred, max_words=36)
    if reason:
        return {}
    n_comp = max(0, len(card.get("entities") or []) - 1)
    return _with_metrics({
        "tid": "",
        "kind": "local",
        "family": "relation",
        "masks": [],
        "card_id": card["id"],
        "lock_card_id": card["id"],
        "evidence": [list(card["span"])],
        "question": question,
        "answer": pred,
        "entity": a,
        "fact_id": "",
        "confidence": float(card.get("confidence") or 0.0),
    }, n_competitors=n_comp)


def _visual_same(
    early: Dict[str, Any],
    late: Dict[str, Any],
    ea: Dict[str, Any],
    eb: Dict[str, Any],
    video_path: str,
    client: VLMClient | None,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    cache: Dict[tuple, Dict[str, Any]],
    n_used: List[int],
) -> bool | None:
    """Frame check for one identity edge. None = no VLM, keep the CPU pair."""
    if client is None:
        return None
    key = (
        str(early.get("id") or ""),
        str(late.get("id") or ""),
        str(ea.get("slot") or ""),
        str(eb.get("slot") or ""),
    )
    if key not in cache:
        if n_used[0] >= MAX_IDENTITY_LINKS:
            return False
        cache[key] = confirm_link(
            early, late, ea, eb, video_path, client,
            cache_dir, video_uid, image_mode,
        )
        n_used[0] += 1
    return bool(cache[key].get("same"))


def _listed_kind(name: str, cards: Sequence[Dict[str, Any]]) -> str:
    want = re.sub(r"\s+", " ", (name or "").strip()).rstrip(".").lower()
    for card in cards or []:
        for ent in card.get("entities") or []:
            got = re.sub(
                r"\s+", " ", bare_name(ent.get("name") or ""),
            ).rstrip(".").lower()
            if got == want:
                return (str(ent.get("kind") or "") or kind_of(name)).lower()
    return kind_of(name)


def drop_generic_first_options(
    tasks: Sequence[Dict[str, Any]],
    cards: Sequence[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """choices.py can still inject 'people'/'person' as first distractors.

    It can also mix a person gold with food/object options because chef/chicken
    both fall in answer_type 'other'. Drop those rather than ship a grammar leak.
    """
    out: List[Dict[str, Any]] = []
    for task in tasks:
        if task.get("family") != "first":
            out.append(dict(task))
            continue
        gold = str(task.get("gold") or "")
        if is_generic_person_name(gold):
            continue
        choices = task.get("choices") or []
        if any(is_generic_person_name(str(c)) for c in choices):
            continue
        want = str(task.get("first_kind") or "").lower() or kind_of(gold)
        if cards is not None and choices and want:
            if any(_listed_kind(str(c), cards) != want for c in choices):
                continue
        out.append(dict(task))
    return out


def sample_tasks(
    cards: Sequence[Dict[str, Any]],
    video_path: str,
    client: VLMClient,
    cache_dir: Path,
    video_uid: str,
    image_mode: str,
    max_local: int = MAX_LOCAL_TASKS,
    max_order: int = MAX_ORDER_TASKS,
    max_first: int = MAX_FIRST_TASKS,
    max_later: int = MAX_LATER_TASKS,
    max_count: int = MAX_COUNT_TASKS,
    max_change: int = MAX_CHANGE_TASKS,
    max_cause: int = MAX_CAUSE_TASKS,
    max_with: int = MAX_WITH_TASKS,
    max_relation: int = MAX_RELATION_TASKS,
    max_split: int = MAX_SPLIT_TASKS,
    enable_reason: bool = False,
    fine_cards: Sequence[Dict[str, Any]] | None = None,
    max_gist: int = MAX_GIST_TASKS,
) -> List[Dict[str, Any]]:
    coarse_in = list(cards)
    fine = list(fine_cards) if fine_cards is not None else coarse_in
    if coarse_in and all(c.get("layer") == "event" for c in coarse_in):
        events = coarse_in
    elif fine_cards is not None:
        events = fuse_event_cards(coarse_in, fine)
    else:
        events = coarse_in
    events_by_id = {str(c.get("id") or ""): c for c in events}
    fine_by_src: Dict[str, Dict[str, Any]] = {}
    for card in fine:
        src = str(card.get("source_id") or "")
        if src:
            fine_by_src[src] = card
        cid = str(card.get("id") or "")
        if cid and cid not in fine_by_src:
            fine_by_src[cid] = card
    identity_cache: Dict[tuple, Dict[str, Any]] = {}
    n_identity = [0]
    locals_: List[Dict[str, Any]] = []
    for card in fine:
        parent = events_by_id.get(str(card.get("source_id") or ""))
        for fact in card_facts(card):
            task = _local_task(card, fact, compete_card=parent)
            if task:
                locals_.append(task)
    rank = {"L4": 3, "L3": 2, "L2": 1, "L1": 0}
    locals_.sort(key=lambda t: (
        rank.get(t.get("difficulty") or "", 0),
        t["confidence"],
    ), reverse=True)
    picked = locals_[:max_local]

    for group in order_groups(events):
        if sum(1 for t in picked if t.get("family") == "order") >= max_order:
            break
        task = _order_task(group)
        if task:
            picked.append(task)

    if max_gist > 0:
        gist = _gist_task(events)
        if gist:
            picked.append(gist)

    for early, late, ea, eb in first_pairs(events):
        if sum(1 for t in picked if t.get("family") == "first") >= max_first:
            break
        task = _first_task(early, late, ea, eb)
        if task:
            picked.append(task)

    for early, late, ea, eb in later_pairs(events):
        if sum(1 for t in picked if t.get("family") == "later") >= max_later:
            break
        task = _later_task(early, late, ea, eb)
        if task:
            picked.append(task)

    for early, late, ea, eb in later_pairs(events):
        if sum(1 for t in picked if t.get("family") == "change") >= max_change:
            break
        task = _change_task(early, late, ea, eb, fine_by_src)
        if task:
            picked.append(task)

    fact_pool = list(events) + list(fine)
    n_cause_checks = 0
    for early, late, ea, eb, fact in causal_pairs(events, fine):
        if max_cause <= 0:
            break
        if sum(1 for t in picked if t.get("family") == "cause") >= max_cause:
            break
        if client is None:
            break
        if n_cause_checks >= MAX_CAUSE_CHECKS:
            break
        n_cause_checks += 1
        if cause_text_prior(
            early, late, ea, eb, fact, video_path, client,
            cache_dir, video_uid, image_mode,
        ):
            continue
        vis = confirm_cause(
            early, late, ea, eb, fact, video_path, client,
            cache_dir, video_uid, image_mode, with_frames=True,
        )
        if not vis.get("leads_to"):
            continue
        task = _cause_task(early, late, ea, eb, fact, fact_pool)
        if task:
            task["cause"] = {
                "confidence": vis.get("confidence"),
                "n_frames": vis.get("n_frames"),
            }
            picked.append(task)

    for card, label, n in count_groups(events):
        if sum(1 for t in picked if t.get("family") == "count") >= max_count:
            break
        task = _count_task(card, label, n)
        if task:
            picked.append(task)

    for card, subj, obj, pred in relation_triples(events):
        if sum(1 for t in picked if t.get("family") == "relation") >= max_relation:
            break
        task = _relation_task(card, subj, obj, pred)
        if task:
            picked.append(task)

    for card, left, right in cooccur_pairs(events):
        if sum(1 for t in picked if t.get("family") == "with") >= max_with:
            break
        task = _with_task(card, left, right)
        if task:
            picked.append(task)

    split_cands: List[Dict[str, Any]] = []
    if enable_reason and max_split > 0:
        linked = 0
        link_cache: Dict[tuple, Dict[str, Any]] = {}
        for early, late, early_ent, late_ent, fact in reason_pairs(events):
            if len(split_cands) >= max_split:
                break
            key = (
                early["id"], late["id"],
                early_ent.get("slot") or "", late_ent.get("slot") or "",
            )
            if key not in link_cache:
                if linked >= MAX_SPLIT_LINKS:
                    break
                link_cache[key] = confirm_link(
                    early, late, early_ent, late_ent, video_path, client,
                    cache_dir, video_uid, image_mode,
                )
                linked += 1
            link = link_cache[key]
            if not link.get("same"):
                continue
            task = _split_task(early, late, early_ent, late_ent, fact)
            if not task:
                continue
            task["link"] = {
                "confidence": link.get("confidence"),
                "n_frames": link.get("n_frames"),
            }
            split_cands.append(task)
        split_cands.sort(key=lambda t: t["confidence"], reverse=True)

    used_q = {t["question"].lower() for t in picked}
    out = list(picked)
    for task in split_cands:
        if task["question"].lower() in used_q:
            continue
        used_q.add(task["question"].lower())
        out.append(task)
        if sum(1 for t in out if t.get("family") == "reason") >= max_split:
            break
    # Drop duplicate questions from order/first/detail. MCQ options are not
    # attached yet, and every `first` task now shares one stem, so the key
    # includes the gold answer or they would all collapse into one.
    final: List[Dict[str, Any]] = []
    seen = set()
    for task in out:
        key = (
            (task.get("question") or "").lower(),
            (task.get("answer") or "").lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        final.append(task)
    for i, task in enumerate(final, 1):
        task["tid"] = f"T{i:03d}"
    return final
