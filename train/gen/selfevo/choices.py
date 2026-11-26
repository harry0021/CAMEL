"""Build 4-way MCQ options from graph nodes. CPU only; no VLM calls."""

from __future__ import annotations

import re
from itertools import permutations
from typing import Any, Dict, List, Sequence

from .config import MAX_ROLE_WORDS, MIN_ROLE_WORDS
from .masks import _stable_perm
from .text import (
    answers_match,
    bare_name,
    looks_like_role,
    same_answer_type,
)
from .world import card_facts

_LETTERS = "ABCD"
# Families whose stem refers to "these options" and cannot stand open-ended.
_OPTION_ONLY_FAMILIES = {"first"}


def attach_mcq(
    task: Dict[str, Any],
    coarse: Sequence[Dict[str, Any]] | None = None,
    fine: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    rec = dict(task)
    gold = str(rec.get("gold") or rec.get("answer") or "").strip()
    rec["gold"] = gold
    if rec.get("choices"):
        return rec
    distractors = _distractors(rec, list(coarse or []), list(fine or []))
    stem = (rec.get("question") or "").split("\nOptions:")[0].lower()
    # A distractor echoed verbatim by the stem is eliminable without frames,
    # which narrows the field for free. Drop those before counting to 3.
    distractors = [
        d for d in distractors
        if _norm(d).lower() not in stem
    ]
    if len(distractors) < 3 or not gold:
        return rec
    options = [gold] + distractors[:3]
    key = f"mcq|{rec.get('tid')}|{rec.get('family')}|{gold}"
    perm = _stable_perm(key, 4)
    shuffled = [options[i] for i in perm]
    rec["choices"] = shuffled
    rec["answer"] = _LETTERS[shuffled.index(gold)]
    rec["question"] = _append_options(rec.get("question") or "", shuffled)
    return rec


def attach_mcq_batch(
    tasks: Sequence[Dict[str, Any]],
    coarse: Sequence[Dict[str, Any]] | None = None,
    fine: Sequence[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in tasks:
        rec = attach_mcq(t, coarse, fine)
        # `first` stems read "Who out of these options ...": with no options
        # the question is unanswerable, so drop it rather than ship it open.
        if not rec.get("choices") and rec.get("family") in _OPTION_ONLY_FAMILIES:
            continue
        out.append(rec)
    return out


def _append_options(question: str, choices: Sequence[str]) -> str:
    q = (question or "").rstrip()
    if re.search(r"\boptions\s*:", q, re.I):
        return q
    lines = [q, "Options:"]
    for i, c in enumerate(choices):
        lines.append(f"{_LETTERS[i]}. {c}")
    return "\n".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).rstrip(".")


def _distinct(
    items: Sequence[str],
    gold: str,
    *,
    fuzzy: bool = True,
    typed: bool = True,
) -> List[str]:
    """Candidate distractors: distinct from gold, and of the same answer type.

    Type matching is what stops "what is he wearing?" from being surrounded
    by three action phrases — with mixed types the grammatical class alone
    identifies the gold option and no frame is needed.
    """
    out: List[str] = []
    for raw in items:
        item = _norm(raw)
        if not item:
            continue
        if typed and not same_answer_type(item, gold):
            continue
        if fuzzy:
            if answers_match(item, gold):
                continue
            if any(answers_match(item, prev) for prev in out):
                continue
        else:
            if item == _norm(gold) or item in out:
                continue
        out.append(item)
    return out


def _pick(
    pool: Sequence[str],
    gold: str,
    key: str,
    k: int = 3,
    *,
    fuzzy: bool = True,
    typed: bool = True,
) -> List[str]:
    uniq = _distinct(pool, gold, fuzzy=fuzzy, typed=typed)
    if len(uniq) < k:
        return []
    order = _stable_perm(key, len(uniq))
    return [uniq[i] for i in order[:k]]


def _predicate_pool(cards: Sequence[Dict[str, Any]]) -> List[str]:
    """Predicates written on acts_on edges, for relation-family distractors."""
    out: List[str] = []
    for card in cards:
        for rel in card.get("relations") or []:
            pred = _norm(rel.get("predicate") or "")
            if pred:
                out.append(pred)
    return out


def _pool(cards: Sequence[Dict[str, Any]]) -> tuple[List[str], List[str], List[str]]:
    names: List[str] = []
    roles: List[str] = []
    facts: List[str] = []
    for card in cards:
        for ent in card.get("entities") or []:
            name = bare_name(ent.get("name") or "")
            if name:
                names.append(name)
            role = _norm(ent.get("role") or "")
            if looks_like_role(role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
                roles.append(role)
        for fact in card_facts(card):
            ans = _norm(fact.get("answer") or "")
            if ans:
                facts.append(ans)
    return names, roles, facts


def _debut_times(cards: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Earliest span start on which each bare entity name is mentioned."""
    out: Dict[str, float] = {}
    for card in sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0])):
        t0 = float((card.get("span") or [0, 0])[0])
        for ent in card.get("entities") or []:
            name = _norm(bare_name(ent.get("name") or ""))
            if not name:
                continue
            if name not in out or t0 < out[name]:
                out[name] = t0
    return out


def _first_distractors(
    rec: Dict[str, Any],
    cards: Sequence[Dict[str, Any]],
    key: str,
) -> List[str]:
    """Entities that genuinely debut LATER than the gold entity.

    A distractor that actually appears before the gold would make the
    question wrong, so debut time is checked rather than assumed.
    """
    gold = _norm(str(rec.get("gold") or ""))
    debut = _debut_times(cards)
    gold_t = debut.get(gold)
    if gold_t is None:
        gold_t = float(rec.get("gold_debut") or 0.0)
    picked: List[str] = []
    # The verified partner from the retrieval graph goes in first.
    for must in rec.get("must_distractors") or []:
        item = _norm(must)
        if item and item != gold and not answers_match(item, gold):
            picked.append(item)
    later = [
        name for name, t in debut.items()
        if t > gold_t + 0.25
        and name != gold
        and not answers_match(name, gold)
        and not any(answers_match(name, p) for p in picked)
    ]
    later = _distinct(later, gold, typed=True)
    if picked:
        later = [n for n in later if not answers_match(n, picked[0])]
    need = 3 - len(picked)
    if len(later) < need:
        return []
    order = _stable_perm(key, len(later))
    picked.extend(later[i] for i in order[:need])
    return picked[:3]


def _order_perms(gold: str) -> List[str]:
    parts = [p.strip() for p in gold.split(",") if p.strip()]
    if len(parts) < 3:
        return []
    return [", ".join(p) for p in permutations(parts) if ", ".join(p) != gold]


def _distractors(
    rec: Dict[str, Any],
    coarse: Sequence[Dict[str, Any]],
    fine: Sequence[Dict[str, Any]],
) -> List[str]:
    gold = str(rec.get("gold") or rec.get("answer") or "").strip()
    family = rec.get("family") or ""
    key = f"dist|{rec.get('tid')}|{family}|{gold}"
    if family in {"order", "gist"}:
        return _pick(_order_perms(gold), gold, key, 3, fuzzy=False, typed=False)
    if family == "first":
        return _first_distractors(rec, list(coarse), key)
    names, roles, facts = _pool(list(coarse) + list(fine))
    if family == "later":
        return _pick(roles, gold, key, 3)
    if family == "relation":
        # Other interactions first, then plain roles: both are action phrases,
        # so answer_type keeps them in the same bucket as the gold predicate.
        return _pick(_predicate_pool(list(coarse) + list(fine)) + roles, gold, key, 3)
    if family == "with":
        return _pick(names + roles, gold, key, 3)
    if family == "count":
        return []
    return _pick(facts + roles + names, gold, key, 3)
