"""Retrieval graph over observation cards.

An event node is a chronicle span. A closer look on that same span fills
its entity inventory, roles, and acts_on edges. When the close look already
named people, those names are the inventory — unmatched chronicle aliases
are not unioned in. Chronicle P-ids persist on bound individuals; extras
have no P. later/first walk P equality, not a name-string matcher.
count is how many distinct same-class names sit on one card (one span's
frames), not how many times a P comes and goes. Mixed leftover objects
are not a class. One (scene, class) pair yields one question.
cause (F2) is a later pair plus an early fact, after a yes/no edge filter.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Set, Tuple

from .config import (
    ANSWER_COMPETE_JACCARD,
    EVENT_OVERLAP_MAX,
    LOCK_FACT_OVERLAP,
    MAX_ENTITIES_PER_CARD,
    MAX_ORDER_EVENTS,
    MAX_ROLE_WORDS,
    MIN_COUNT_EVENTS,
    MIN_ORDER_EVENTS,
    MIN_ROLE_WORDS,
)
from .text import (
    COLOR_WORDS,
    answers_match,
    bare_name,
    content_overlap,
    content_tokens,
    individuating_tokens,
    is_bare_kind_name,
    is_generic_person_name,
    is_bodypart_head,
    is_bodypart_placeholder,
    jaccard,
    kind_of,
    lacks_individuating_content,
    looks_like_overlay_answer,
    looks_like_overlay_question,
    looks_like_role,
    mention_in_text,
    mention_regex,
    object_class_stem,
    one_name_is_bare_kind,
    referring_forms,
    same_object_class,
    worn,
    words,
)
from .world import (
    card_facts,
    entity_by_slot,
    entity_pid,
    likely_same,
    name_key,
    parse_pid,
    role_hidden_in_late,
    same_pid,
)

Walk = Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]


def same_scene(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """True if two cards were labeled with the same setting.

    A missing label is not compatible. Token-set equality only: a proper
    subset (`lake shore` ⊂ `shallow lake shore`) glued flamingo and baboon
    events into one order question. Modifier-only extras are not a match.
    """
    sa = str(a.get("scene") or "").strip().lower()
    sb = str(b.get("scene") or "").strip().lower()
    if not sa or not sb:
        return False
    if sa == sb:
        return True
    ta, tb = set(content_tokens(sa)), set(content_tokens(sb))
    return bool(ta) and ta == tb


def scene_coherent(cards: Sequence[Dict[str, Any]]) -> bool:
    """Every card in an order/gist group must share a setting with the first.

    Without this the sampler built "1. hands work on a necklace 2. zebras
    fight 3. sandstorm moves across desert" from a documentary reel: three
    unrelated topics whose order is guessable from topic prior alone, with
    no temporal reasoning involved.
    """
    rows = list(cards)
    if len(rows) < 2:
        return True
    return all(same_scene(rows[0], other) for other in rows[1:])


_INVENTORY_DROP_OK = {"no_facts"}


def _named_entities(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for ent in rows or []:
        if not isinstance(ent, dict):
            continue
        if not str(ent.get("name") or "").strip():
            continue
        out.append(dict(ent))
    return out


def _bind_pid(
    base: Sequence[Dict[str, Any]],
    fe: Dict[str, Any],
) -> str:
    """Copy the chronicle P onto a close-look entity. Extras get none.

    Slot alone is not identity: fine may reuse E1 for someone new.
    """
    fn = name_key(str(fe.get("name") or ""))
    for ent in base:
        if fn and name_key(str(ent.get("name") or "")) == fn and entity_pid(ent):
            return entity_pid(ent)
    fp = parse_pid(fe.get("pid") or fe.get("id") or "") or entity_pid(fe)
    if fp and any(entity_pid(ent) == fp for ent in base):
        return fp
    return ""


def _merge_entities(
    base: Sequence[Dict[str, Any]],
    closer: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Close-look census wins. Unmatched chronicle names are not appended.

    P-ids stay on the chronicle individuals the close look bound. New
    people in the frames have no P and do not enter later/first/count.
    Empty roles on a bound entity may still take the chronicle role.
    """
    closer_ents = _named_entities(closer)
    if not closer_ents:
        return _named_entities(base)[:MAX_ENTITIES_PER_CARD]
    out = [dict(e) for e in closer_ents]
    base_ents = _named_entities(base)
    for fe in out:
        pid = _bind_pid(base_ents, fe)
        if pid:
            fe["pid"] = pid
        else:
            fe.pop("pid", None)
        if str(fe.get("role") or "").strip():
            continue
        for ent in base_ents:
            if not ent.get("role"):
                continue
            same_name = name_key(str(ent.get("name") or "")) == name_key(
                str(fe.get("name") or "")
            )
            if same_pid(ent, fe) or same_name:
                fe["role"] = ent["role"]
                break
    return out[:MAX_ENTITIES_PER_CARD]


def _inventory_by_source(
    fine: Sequence[Dict[str, Any]],
    extra: Sequence[Dict[str, Any]] | None,
) -> Dict[str, Dict[str, Any]]:
    """Kept fine cards win. A no_facts look still donates its entity list."""
    by_src: Dict[str, Dict[str, Any]] = {}
    for card in fine:
        src = str(card.get("source_id") or "")
        if src:
            by_src[src] = card
    for card in extra or []:
        if card.get("supported"):
            continue
        if str(card.get("drop_reason") or "") not in _INVENTORY_DROP_OK:
            continue
        if not _named_entities(card.get("entities") or []):
            continue
        src = str(card.get("source_id") or "")
        if src and src not in by_src:
            by_src[src] = card
    return by_src


def fuse_event_cards(
    coarse: Sequence[Dict[str, Any]],
    fine: Sequence[Dict[str, Any]],
    extra: Sequence[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    """One event node per chronicle span, inventory filled from the close look.

    Sentence and times stay on the chronicle so order phrases stay a timeline.
    Facts stay on the fine card — detail still reads those. Empty facts on
    the event node are intentional, not a drop of the event. Fine names
    replace the chronicle census; unmatched coarse aliases are dropped.
    """
    inv = _inventory_by_source(fine, extra)
    out: List[Dict[str, Any]] = []
    for card in coarse:
        row = dict(card)
        look = inv.get(str(card.get("id") or ""))
        if look:
            row["entities"] = _merge_entities(
                card.get("entities") or [],
                look.get("entities") or [],
            )
            fs = str(look.get("scene") or "").strip()
            if fs:
                row["scene"] = fs
            rels = [dict(r) for r in (look.get("relations") or []) if isinstance(r, dict)]
            if rels:
                row["relations"] = rels
            row["inventory"] = "fine"
        else:
            row["inventory"] = "coarse"
        row["facts"] = []
        row["fact"] = {}
        row["layer"] = "event"
        out.append(row)
    return out


def build_graph(cards: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    mentions: List[Dict[str, Any]] = []
    facts: List[Dict[str, Any]] = []
    edges: List[Dict[str, str]] = []
    ordered = sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0]))
    for card in ordered:
        cid = str(card.get("id") or "")
        for ent in card.get("entities") or []:
            mid = f"{cid}:{ent.get('slot') or ''}"
            mentions.append({
                "id": mid,
                "card_id": cid,
                "slot": ent.get("slot") or "",
                "pid": entity_pid(ent),
                "name": ent.get("name") or "",
                "kind": ent.get("kind") or "",
                "role": ent.get("role") or "",
            })
            edges.append({"rel": "in", "src": cid, "dst": mid})
        for fact in card_facts(card):
            if not fact.get("fid") and not fact.get("question"):
                continue
            about = str(fact.get("about") or "")
            fid = str(fact.get("fid") or "")
            facts.append({
                "id": fid,
                "card_id": cid,
                "about": about,
                "question": fact.get("question") or "",
                "answer": fact.get("answer") or "",
            })
            if about:
                edges.append({"rel": "about", "src": fid, "dst": f"{cid}:{about}"})
        ents = list(card.get("entities") or [])
        for i, left in enumerate(ents):
            for right in ents[i + 1:]:
                edges.append({
                    "rel": "cooccur",
                    "src": f"{cid}:{left.get('slot')}",
                    "dst": f"{cid}:{right.get('slot')}",
                })
        # Semantic edges written by the observer: who did what to whom.
        # cooccur/before/same_cand carry no semantics, so these are the only
        # edges that say anything beyond "seen together" / "seen later".
        for rel in card.get("relations") or []:
            subj, obj = rel.get("subject"), rel.get("object")
            if not subj or not obj:
                continue
            edges.append({
                "rel": "acts_on",
                "src": f"{cid}:{subj}",
                "dst": f"{cid}:{obj}",
                "predicate": rel.get("predicate") or "",
            })
    for a, b in zip(ordered, ordered[1:]):
        edges.append({"rel": "before", "src": a["id"], "dst": b["id"]})
    card_t = {
        str(c.get("id") or ""): float((c.get("span") or [0, 0])[0])
        for c in ordered
    }
    # Chain, not a clique: next later mention of this P-id.
    for left in mentions:
        if not entity_pid(left):
            continue
        lt = card_t.get(left["card_id"], 0.0)
        best = None
        best_t = None
        for right in mentions:
            if right["card_id"] == left["card_id"]:
                continue
            if not same_pid(left, right):
                continue
            rt = card_t.get(right["card_id"], 0.0)
            if rt <= lt:
                continue
            if best is None or rt < best_t:
                best = right
                best_t = rt
        if best:
            edges.append({"rel": "same_cand", "src": left["id"], "dst": best["id"]})
    pairs = reason_pairs(cards)
    walks = [
        {
            "early": early["id"],
            "late": late["id"],
            "early_slot": early_ent.get("slot") or "",
            "late_slot": late_ent.get("slot") or "",
            "role": early_ent.get("role") or "",
            "fact_id": fact.get("fid") or "",
        }
        for early, late, early_ent, late_ent, fact in pairs
    ]
    orders = [
        {"cards": [c["id"] for c in group], "phrases": [event_phrase(c) for c in group]}
        for group in order_groups(cards)
    ]
    firsts = [
        {
            "early_card": a["id"],
            "late_card": b["id"],
            "early_name": ea.get("name") or "",
            "late_name": eb.get("name") or "",
            "kind": ea.get("kind") or "",
        }
        for a, b, ea, eb in first_pairs(cards)
    ]
    laters = [
        {
            "early_card": a["id"],
            "late_card": b["id"],
            "name": ea.get("name") or "",
            "early_role": ea.get("role") or "",
            "late_role": eb.get("role") or "",
        }
        for a, b, ea, eb in later_pairs(cards)
    ]
    causes = [
        {
            "early_card": a["id"],
            "late_card": b["id"],
            "name": ea.get("name") or "",
            "early_fact": fact.get("answer") or "",
            "late_role": eb.get("role") or "",
        }
        for a, b, ea, eb, fact in causal_pairs(cards)
    ]
    counts = [
        {
            "card_id": card["id"],
            "label": label,
            "n": n,
        }
        for card, label, n in count_groups(cards)
    ]
    rels = [
        {
            "card_id": card["id"],
            "subject": subj.get("name") or "",
            "predicate": pred,
            "object": obj.get("name") or "",
        }
        for card, subj, obj, pred in relation_triples(cards)
    ]
    withs = [
        {
            "card_id": card["id"],
            "anchor": a.get("name") or "",
            "other": b.get("name") or "",
        }
        for card, a, b in cooccur_pairs(cards)
    ]
    return {
        "nodes": {"mentions": mentions, "facts": facts},
        "edges": edges,
        "reason_walks": walks,
        "order_groups": orders,
        "first_pairs": firsts,
        "later_pairs": laters,
        "causal_pairs": causes,
        "count_groups": counts,
        "with_pairs": withs,
        "relation_triples": rels,
        "n_mentions": len(mentions),
        "n_facts": len(facts),
        "n_same_cand": sum(1 for e in edges if e.get("rel") == "same_cand"),
        "n_acts_on": sum(1 for e in edges if e.get("rel") == "acts_on"),
        "n_reason_walks": len(walks),
        "n_order_groups": len(orders),
        "n_first_pairs": len(firsts),
        "n_later_pairs": len(laters),
        "n_causal_pairs": len(causes),
        "n_count_groups": len(counts),
        "n_with_pairs": len(withs),
        "n_relation_triples": len(rels),
    }


def _mention_in_question(name: str, question: str) -> bool:
    return mention_in_text(name, question)


def fact_question_core(question: str, names: Sequence[str]) -> Set[str]:
    """Content tokens of a question after entity mentions are stripped."""
    q = question or ""
    for name in names:
        for form in referring_forms(name):
            if len(form) < 3:
                continue
            pat = mention_regex(form)
            if not pat:
                continue
            q = re.sub(pat, " ", q, flags=re.I)
    return set(content_tokens(q))


def _card_names(card: Dict[str, Any]) -> List[str]:
    return [str(e.get("name") or "") for e in card.get("entities") or []]


def has_answer_competitor(
    late: Dict[str, Any],
    late_ent: Dict[str, Any],
    answer_fact: Dict[str, Any],
) -> bool:
    """True iff another same-kind entity has a parallel fact with a different answer.

    Two people in frame is not enough: the asked attribute must have a
    distractor for THIS question, or the late clip still uniquely names it.
    """
    kind = late_ent.get("kind") or ""
    names = _card_names(late)
    core = fact_question_core(answer_fact.get("question") or "", names)
    if not core:
        return False
    ans = answer_fact.get("answer") or ""
    about = str(answer_fact.get("about") or late_ent.get("slot") or "")
    for other in late.get("entities") or []:
        if str(other.get("slot") or "") == about:
            continue
        if (other.get("kind") or "") != kind:
            continue
        for fact in card_facts(late):
            if str(fact.get("about") or "") != str(other.get("slot") or ""):
                continue
            other_core = fact_question_core(fact.get("question") or "", names)
            if not other_core:
                continue
            overlap = jaccard(core, other_core)
            if overlap < ANSWER_COMPETE_JACCARD and len(core & other_core) < 2:
                continue
            if answers_match(ans, fact.get("answer") or ""):
                continue
            return True
    return False


def lock_collides_with_fact(
    role: str,
    fact: Dict[str, Any],
    late_ent: Dict[str, Any],
) -> bool:
    """Do not ask an attribute the lock already states, or the early action itself."""
    ans = fact.get("answer") or ""
    q = fact.get("question") or ""
    if ans and (answers_match(role, ans) or content_overlap(role, ans) >= LOCK_FACT_OVERLAP):
        return True
    core = fact_question_core(q, [late_ent.get("name") or ""])
    role_toks = set(content_tokens(role))
    if role_toks and core and (len(role_toks & core) / len(role_toks)) >= 0.5:
        return True
    return False


def _answer_in_early(answer: str, early: Dict[str, Any]) -> bool:
    if not answer:
        return False
    for fact in card_facts(early):
        if answers_match(answer, fact.get("answer") or ""):
            return True
    for ent in early.get("entities") or []:
        role = ent.get("role") or ""
        if role and (
            answers_match(answer, role)
            or content_overlap(answer, role) >= LOCK_FACT_OVERLAP
        ):
            return True
    return False


def reason_pairs(cards: Sequence[Dict[str, Any]]) -> List[Walk]:
    """Identity on an early card, attribute on a late card, competing answer.

    The late fact is not used just because two people share a kind. There
    must be a parallel fact with a different answer, the lock must not be
    the asked event, and the answer must not already live on the early card.
    """
    out: List[Walk] = []
    for late in cards:
        late_t0 = float((late.get("span") or [0, 0])[0])
        for fact in card_facts(late):
            late_ent = entity_by_slot(late, fact.get("about") or "")
            if not late_ent or not (late_ent.get("name") or ""):
                continue
            if not _mention_in_question(late_ent.get("name") or "", fact.get("question") or ""):
                continue
            if not has_answer_competitor(late, late_ent, fact):
                continue
            ans = fact.get("answer") or ""
            for early in cards:
                if early["id"] == late["id"]:
                    continue
                if float((early.get("span") or [0, 0])[1]) > late_t0 - 0.5:
                    continue
                if _answer_in_early(ans, early):
                    continue
                for early_ent in early.get("entities") or []:
                    if not same_pid(early_ent, late_ent):
                        continue
                    role = early_ent.get("role") or ""
                    if not looks_like_role(role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
                        continue
                    if not role_hidden_in_late(role, late.get("sentence") or ""):
                        continue
                    if not role_hidden_in_late(role, fact.get("question") or ""):
                        continue
                    if lock_collides_with_fact(role, fact, late_ent):
                        continue
                    out.append((early, late, early_ent, late_ent, fact))
    out.sort(key=_walk_score, reverse=True)
    seen = set()
    uniq: List[Walk] = []
    for pair in out:
        key = (pair[1]["id"], pair[4].get("fid") or pair[4].get("question") or "")
        if key in seen:
            continue
        seen.add(key)
        uniq.append(pair)
    return uniq


def _walk_score(pair: Walk) -> float:
    early_ent, late_ent = pair[2], pair[3]
    return float(len(set(words(early_ent.get("name") or "")) & set(words(late_ent.get("name") or ""))))


_CONNECTOR_RE = re.compile(
    r"\s*(?:,\s*(?:then|finally|and then)\b|;|\bthen\b|\bfinally\b|\bwhile\b|\bbut\b)\s*",
    re.I,
)


def _card_main_entity(card: Dict[str, Any]) -> Dict[str, Any]:
    facts = card_facts(card)
    about = str((facts[0].get("about") if facts else "") or "")
    ent = entity_by_slot(card, about) if about else {}
    if not ent:
        ents = list(card.get("entities") or [])
        ent = ents[0] if ents else {}
    return ent


def event_phrase(card: Dict[str, Any], max_words: int = 12) -> str:
    """One single-clause phrase naming who did what on this card.

    Built only from fields already written by observe (entity name + its
    role, both already clause-limited by looks_like_role). If no entity has
    a usable role, take the sentence's FIRST clause up to a connector word
    (then/while/finally/;) rather than the whole multi-action sentence, so
    an order option is never a run-on of several events.
    """
    ent = _card_main_entity(card)
    name = re.sub(r"\s+", " ", str(ent.get("name") or "").strip())
    role = re.sub(r"\s+", " ", str(ent.get("role") or "").strip()).rstrip(".")
    if name and role:
        return f"{name} {role}"
    sent = str(card.get("sentence") or "").strip()
    if not sent:
        return ""
    first = sent.split(".")[0].strip()
    first = _CONNECTOR_RE.split(first)[0].strip()
    if not first or len(first.split()) > max_words:
        return ""
    return first


def _non_overlapping(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    a0, a1 = float(a["span"][0]), float(a["span"][1])
    b0, b1 = float(b["span"][0]), float(b["span"][1])
    return a1 <= b0 + 0.25 or b1 <= a0 + 0.25


def distinct_event_cards(
    cards: Sequence[Dict[str, Any]],
    max_overlap: float = EVENT_OVERLAP_MAX,
) -> List[Dict[str, Any]]:
    picked: List[Dict[str, Any]] = []
    for card in sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0])):
        phrase = event_phrase(card)
        if len(phrase.split()) < 4:
            continue
        if picked and not _non_overlapping(picked[-1], card):
            continue
        # Compare the ACTION, not name+action. One cook doing three steps
        # shares the actor name in every phrase, which used to push overlap
        # past the gate and wipe out order groups for procedural videos
        # (the long-standing "cooking order = 0" symptom).
        act = _action_part(card)
        if any(
            content_overlap(act, _action_part(prev)) >= max_overlap
            for prev in picked
        ):
            continue
        # Same setting as what we already picked. A documentary reel that
        # cuts between unrelated topics must not become one order question.
        if picked and not same_scene(picked[0], card):
            continue
        picked.append(card)
    return picked


def _action_part(card: Dict[str, Any]) -> str:
    """The action of a card, with the actor name removed.

    event_phrase is "<name> <role>"; two steps by the same person overlap
    heavily on the name alone, which is not evidence of a repeated event.
    """
    ent = _card_main_entity(card)
    role = re.sub(r"\s+", " ", str(ent.get("role") or "").strip()).rstrip(".")
    if role:
        return role
    return event_phrase(card)


def _same_actor_triple(group: Sequence[Dict[str, Any]]) -> bool:
    """True if every card's main entity is the same individual.

    Unused by order sampling: distinct actions by one person are valid
    order options. Kept for tests and debug.
    """
    ents = [_card_main_entity(c) for c in group]
    if len(ents) < 2 or not all(ents):
        return False
    for i, left in enumerate(ents):
        for right in ents[i + 1:]:
            if not likely_same(left, right):
                return False
    return True


def order_groups(
    cards: Sequence[Dict[str, Any]],
    min_n: int = MIN_ORDER_EVENTS,
    max_n: int = MAX_ORDER_EVENTS,
    max_groups: int = 8,
) -> List[List[Dict[str, Any]]]:
    """Non-overlapping triples of distinct observed events, plus one long-range
    triple and (when max_n >= 4) one four-event spread.
    """
    seq = distinct_event_cards(cards)
    n = max(min_n, 3)
    groups: List[List[Dict[str, Any]]] = []
    i = 0
    while i + n <= len(seq) and len(groups) < max_groups:
        cand = seq[i:i + n]
        if scene_coherent(cand):
            groups.append(cand)
        i += n
    if len(seq) >= n + 2:
        extra = [seq[0], seq[len(seq) // 2], seq[-1]]
        phrases = [event_phrase(c) for c in extra]
        spread = (
            len({c["id"] for c in extra}) == len(extra)
            and scene_coherent(extra)
            and all(
                content_overlap(phrases[a], phrases[b]) < EVENT_OVERLAP_MAX
                for a in range(len(extra))
                for b in range(a + 1, len(extra))
            )
        )
        if spread:
            ids = {tuple(c["id"] for c in g) for g in groups}
            key = tuple(c["id"] for c in extra)
            if key not in ids:
                groups.append(extra)
    if max_n >= 4 and len(seq) >= 4:
        idxs = sorted({round(i * (len(seq) - 1) / 3) for i in range(4)})
        if len(idxs) == 4:
            four = [seq[i] for i in idxs]
            phrases = [event_phrase(c) for c in four]
            spread = scene_coherent(four) and all(
                content_overlap(phrases[a], phrases[b]) < EVENT_OVERLAP_MAX
                for a in range(4)
                for b in range(a + 1, 4)
            )
            ids = {tuple(c["id"] for c in g) for g in groups}
            key = tuple(c["id"] for c in four)
            if spread and key not in ids:
                groups.append(four)
    return groups[:max_groups]


def _seen_pid(
    ordered: Sequence[Dict[str, Any]],
    idx: int,
    ent: Dict[str, Any],
) -> bool:
    pid = entity_pid(ent)
    if not pid:
        return True
    for card in ordered[:idx]:
        for other in card.get("entities") or []:
            if entity_pid(other) == pid:
                return True
    return False


def _colored_garment_match(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Both names name the same colored garment slot. Used to keep a later
    walk when the scene labels disagree, without welding on `man` alone.
    """
    wa, wb = worn(a.get("name") or ""), worn(b.get("name") or "")
    colored_a = {slot: colors for slot, colors in wa.items() if colors}
    colored_b = {slot: colors for slot, colors in wb.items() if colors}
    if not colored_a or not colored_b:
        return False
    for item, colors_a in colored_a.items():
        colors_b = colored_b.get(item)
        if colors_b and (colors_a & colors_b):
            return True
    return False


LaterPair = Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]
# card, class label ("people" / "animals" / NP head), in-frame quantity
CountGroup = Tuple[Dict[str, Any], str, int]
WithPair = Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]
# early, late, early_ent, late_ent, early_fact
CausalPair = Tuple[
    Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any],
]


def later_pairs(
    cards: Sequence[Dict[str, Any]],
    max_pairs: int = 16,
) -> List[LaterPair]:
    """Same P-id, earlier role, later different role.

    Identity is the chronicle person id. Name-string fuzzy match is not
    a walk. The name stays in the question. The answer is the later action.
    """
    ordered = sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0]))
    out: List[LaterPair] = []
    for i, early in enumerate(ordered):
        seen_pid: Set[str] = set()
        for ea in early.get("entities") or []:
            pid = entity_pid(ea)
            name = str(ea.get("name") or "").strip()
            role = str(ea.get("role") or "").strip()
            if not pid or pid in seen_pid or not name:
                continue
            if is_bodypart_placeholder(name) or is_bodypart_head(name):
                continue
            if not looks_like_role(role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
                continue
            for late in ordered[i + 1:]:
                if not _non_overlapping(early, late):
                    continue
                lb = None
                for ent in late.get("entities") or []:
                    if entity_pid(ent) == pid:
                        lb = ent
                        break
                if not lb:
                    continue
                late_name = str(lb.get("name") or "")
                if is_bodypart_placeholder(late_name) or is_bodypart_head(late_name):
                    break
                late_role = str(lb.get("role") or "").strip()
                if not looks_like_role(late_role, MIN_ROLE_WORDS, MAX_ROLE_WORDS):
                    break
                if content_overlap(role, late_role) >= EVENT_OVERLAP_MAX:
                    break
                seen_pid.add(pid)
                out.append((early, late, ea, lb))
                if len(out) >= max_pairs:
                    return out
                break
    return out


def _fact_card_index(cards: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for card in cards or []:
        cid = str(card.get("id") or "")
        src = str(card.get("source_id") or "")
        if cid:
            out[cid] = card
        if src:
            out[src] = card
    return out


def _entity_facts(card: Dict[str, Any], ent: Dict[str, Any]) -> List[Dict[str, Any]]:
    slot = str(ent.get("slot") or "")
    pid = entity_pid(ent)
    rows: List[Dict[str, Any]] = []
    for fact in card_facts(card):
        about = str(fact.get("about") or "")
        if about and slot and about == slot:
            rows.append(fact)
            continue
        other = entity_by_slot(card, about) if about else {}
        if pid and entity_pid(other) == pid:
            rows.append(fact)
    return rows


def _pick_cause_fact(
    card: Dict[str, Any],
    ent: Dict[str, Any],
    late_role: str,
) -> Dict[str, Any]:
    """An already-written fact about this P that is not the later action."""
    for fact in _entity_facts(card, ent):
        ans = re.sub(r"\s+", " ", str(fact.get("answer") or "").strip())
        fq = str(fact.get("question") or "").strip()
        if not ans or not fq:
            continue
        if looks_like_overlay_question(fq) or looks_like_overlay_answer(ans):
            continue
        if content_overlap(ans, late_role) >= 0.5:
            continue
        if fq.lower().startswith("after "):
            continue
        if re.search(r"\b(name|named|called)\b", fq, re.I):
            continue
        if re.search(r"\bwhat (is|was|does|did)\b.+\b(doing|do)\b", fq, re.I):
            continue
        return fact
    return {}


def causal_pairs(
    cards: Sequence[Dict[str, Any]],
    fact_cards: Sequence[Dict[str, Any]] | None = None,
    max_pairs: int = 8,
) -> List[CausalPair]:
    """Same P later-pair plus an early fact. CPU candidates only.

    The VLM yes/no filter runs later. Temporal adjacency is not a cause.
    """
    index = _fact_card_index(fact_cards if fact_cards is not None else cards)
    out: List[CausalPair] = []
    for early, late, ea, lb in later_pairs(cards, max_pairs=16):
        late_role = re.sub(
            r"\s+", " ", str(lb.get("role") or "").strip(),
        ).rstrip(".")
        look = index.get(str(early.get("id") or "")) or early
        fact = _pick_cause_fact(look, ea, late_role)
        if not fact:
            fact = _pick_cause_fact(early, ea, late_role)
        if not fact:
            continue
        out.append((early, late, ea, lb, fact))
        if len(out) >= max_pairs:
            return out
    return out


def _unique_ents(ents: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same written name, or same P, on one card is one instance."""
    seen_pid: Set[str] = set()
    seen_name: Set[str] = set()
    out: List[Dict[str, Any]] = []
    for ent in ents:
        name = name_key(str(ent.get("name") or ""))
        if not name or name in seen_name:
            continue
        pid = entity_pid(ent)
        if pid and pid in seen_pid:
            continue
        seen_name.add(name)
        if pid:
            seen_pid.add(pid)
        out.append(ent)
    return out


def _countable_ents(card: Dict[str, Any]) -> List[Tuple[Dict[str, Any], str, str]]:
    """Named entities on this card that can be tallied in-frame."""
    out: List[Tuple[Dict[str, Any], str, str]] = []
    for ent in card.get("entities") or []:
        name = str(ent.get("name") or "").strip()
        if (
            not name
            or is_bodypart_placeholder(name)
            or is_bodypart_head(name)
            or is_bare_kind_name(name)
            or is_generic_person_name(name)
        ):
            continue
        kind = (str(ent.get("kind") or "") or kind_of(name)).lower()
        if kind not in {"person", "animal", "object"}:
            kind = kind_of(name)
        stem = object_class_stem(name)
        out.append((ent, kind, stem))
    return out


def count_groups(
    cards: Sequence[Dict[str, Any]],
    min_n: int = MIN_COUNT_EVENTS,
    max_groups: int = 4,
) -> List[CountGroup]:
    """How many distinct same-class names sit on one card.

    People are one class. Objects/animals only count when they share an NP
    head (`jar`/`pizza`). A leftover bag of unrelated objects is not a class.
    Duplicate copies of the same name on one card count as one. Each
    (scene, class) pair keeps the card with the largest n.
    """
    ordered = sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0]))
    best: Dict[tuple, CountGroup] = {}
    for card in ordered:
        ents = _countable_ents(card)
        people = _unique_ents([e for e, kind, _ in ents if kind == "person"])
        by_stem: Dict[str, List[Dict[str, Any]]] = {}
        for ent, kind, stem in ents:
            if kind not in {"object", "animal"} or not stem:
                continue
            by_stem.setdefault(stem, []).append(ent)
        scene = str(card.get("scene") or "").strip().lower()
        cands: List[Tuple[str, int]] = []
        if len(people) >= min_n:
            cands.append(("people", len(people)))
        for stem, members in by_stem.items():
            n = len(_unique_ents(members))
            if n >= min_n:
                cands.append((stem, n))
        for label, n in cands:
            key = (scene, label)
            prev = best.get(key)
            if prev is None or n > prev[2]:
                best[key] = (card, label, n)
    ranked = sorted(
        best.values(),
        key=lambda row: (-row[2], float((row[0].get("span") or [0, 0])[0])),
    )
    return ranked[:max_groups]


RelationTriple = Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]


_SPATIAL_PRED_RE = re.compile(
    r"\b(stand|stands|standing|sit|sits|sitting|lie|lies|lying|lean|leans|leaning|walk|walks|walking|is|are)\b"
    r".{0,24}\b(next to|near|beside|by|behind|around|in front of|close to|opposite|in|on|at|under|inside|outside|within|against|along|across|through|past)\b",
    re.I,
)


def is_spatial_predicate(pred: str) -> bool:
    """True for posture + place (`stands next to`). Kept on the graph as
    acts_on, but not used as a relation question — those are language priors.
    """
    p = re.sub(r"\s+", " ", str(pred or "").strip())
    if not p:
        return True
    return bool(_SPATIAL_PRED_RE.search(p))


def relation_triples(
    cards: Sequence[Dict[str, Any]],
    max_triples: int = 12,
) -> List[RelationTriple]:
    """(card, subject_entity, object_entity, predicate) from acts_on edges.

    These are the only nodes carrying a semantic relation rather than mere
    co-occurrence, so they are the one place a question can ask WHAT one
    entity did TO another - the thing cooccur/before/same_cand cannot express.
    """
    out: List[RelationTriple] = []
    for card in sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0])):
        for rel in card.get("relations") or []:
            pred = str(rel.get("predicate") or "").strip().rstrip(".")
            if not pred:
                continue
            subj = entity_by_slot(card, str(rel.get("subject") or ""))
            obj = entity_by_slot(card, str(rel.get("object") or ""))
            if not subj or not obj:
                continue
            ns, no = str(subj.get("name") or ""), str(obj.get("name") or "")
            if not ns or not no or bare_name(ns).lower() == bare_name(no).lower():
                continue
            if is_bodypart_placeholder(ns) or is_bodypart_head(ns):
                continue
            if is_bare_kind_name(ns) or is_bare_kind_name(no):
                continue
            if is_spatial_predicate(pred):
                continue
            out.append((card, subj, obj, pred))
            if len(out) >= max_triples:
                return out
    return out


def cooccur_pairs(
    cards: Sequence[Dict[str, Any]],
    max_pairs: int = 12,
) -> List[WithPair]:
    """Two named entities on one card. LVB E2O / co-occurrence."""
    out: List[WithPair] = []
    for card in cards:
        ents = []
        for ent in card.get("entities") or []:
            name = str(ent.get("name") or "").strip()
            if (
                not name
                or is_bodypart_placeholder(name)
                or is_bodypart_head(name)
                or is_bare_kind_name(name)
            ):
                continue
            ents.append(ent)
        for i, left in enumerate(ents):
            for right in ents[i + 1:]:
                if likely_same(left, right):
                    continue
                out.append((card, left, right))
                if len(out) >= max_pairs:
                    return out
    return out


FirstPair = Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]

PERSISTENT_ENTITY_FRACTION = 0.4
PERSISTENT_ENTITY_SIM = 0.55


def _persistent_signatures(cards: Sequence[Dict[str, Any]]) -> Set[frozenset]:
    """Entity content-signatures that recur on many cards.

    Generic frequency check, not a keyword list: an object described the
    same way (or near enough — "fire pit" / "metal fire pit") on most of
    the video is not a useful "who/what appears first" anchor, because a
    looker of any single frame already sees it. Signatures are clustered
    by token overlap first, since a VLM rarely names the same background
    prop identically across windows.
    """
    n = len(cards)
    if n < 6:
        # Too few observed cards for a frequency signal to mean anything.
        return set()
    entries: List[Tuple[frozenset, int]] = []
    for idx, card in enumerate(cards):
        seen_this_card: Set[frozenset] = set()
        for ent in card.get("entities") or []:
            name = str(ent.get("name") or "")
            kind = (ent.get("kind") or "") or kind_of(name)
            # Recurring people are the O3O anchors. Frequency only flags
            # background objects (the pot in every window).
            if kind != "object":
                continue
            sig = frozenset(individuating_tokens(name))
            if sig and sig not in seen_this_card:
                seen_this_card.add(sig)
                entries.append((sig, idx))
    sigs = list({sig for sig, _ in entries})
    parent = {sig: sig for sig in sigs}

    def find(x: frozenset) -> frozenset:
        while parent[x] != x:
            x = parent[x]
        return x

    for i, a in enumerate(sigs):
        for b in sigs[i + 1:]:
            ca, cb = a & COLOR_WORDS, b & COLOR_WORDS
            if ca and cb and not (ca & cb):
                continue  # different color stated on both sides: not the same prop
            if jaccard(a, b) >= PERSISTENT_ENTITY_SIM:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    cluster_cards: Dict[frozenset, Set[int]] = {}
    for sig, idx in entries:
        cluster_cards.setdefault(find(sig), set()).add(idx)
    persistent_roots = {
        root for root, idxs in cluster_cards.items()
        if len(idxs) / n >= PERSISTENT_ENTITY_FRACTION
    }
    return {sig for sig in sigs if find(sig) in persistent_roots}


def first_pairs(
    cards: Sequence[Dict[str, Any]],
    max_pairs: int = 24,
) -> List[FirstPair]:
    """Same-kind entities on their debut cards; ask who/what is shown earlier.

    Both mentions must be the first time that P-id appears. A woman
    already shown at t=0 is not 'later' than people in line at t=40.
    Objects must share an NP head (pants/pants, not menu/bird). A bare type
    noun is not a second individual next to a specific description. A
    body-part head ('hand with a spoon') is not a second person. Fine-only
    extras with no P are not first-candidates.
    """
    ordered = sorted(cards, key=lambda c: float((c.get("span") or [0, 0])[0]))
    persistent = _persistent_signatures(ordered)
    raw: List[Tuple[float, FirstPair]] = []
    for i, early in enumerate(ordered):
        for j in range(i + 1, len(ordered)):
            late = ordered[j]
            if not _non_overlapping(early, late):
                continue
            gap = float(late["span"][0]) - float(early["span"][1])
            for ea in early.get("entities") or []:
                na = str(ea.get("name") or "").strip()
                if not entity_pid(ea):
                    continue
                if len(na) < 3 or is_bodypart_placeholder(na) or is_bodypart_head(na):
                    continue
                if is_generic_person_name(na):
                    continue
                if _seen_pid(ordered, i, ea):
                    continue
                ca = individuating_tokens(na)
                if not ca or frozenset(ca) in persistent:
                    continue
                ka = (ea.get("kind") or "") or kind_of(na)
                for eb in late.get("entities") or []:
                    nb = str(eb.get("name") or "").strip()
                    kb = (eb.get("kind") or "") or kind_of(nb)
                    if ka != kb:
                        continue
                    if not entity_pid(eb) or same_pid(ea, eb):
                        continue
                    if len(nb) < 3 or is_bodypart_placeholder(nb) or is_bodypart_head(nb):
                        continue
                    if is_generic_person_name(nb):
                        continue
                    if _seen_pid(ordered, j, eb):
                        continue
                    cb = individuating_tokens(nb)
                    if not cb or frozenset(cb) in persistent:
                        continue
                    if lacks_individuating_content(na, nb):
                        continue
                    if one_name_is_bare_kind(na, nb):
                        continue
                    if ka == "object" and not same_object_class(na, nb):
                        continue
                    if any(same_pid(prev, eb) for prev in early.get("entities") or []):
                        continue
                    raw.append((gap, (early, late, ea, eb)))
    raw.sort(key=lambda row: row[0], reverse=True)
    uniq: List[FirstPair] = []
    seen = set()
    for _gap, pair in raw:
        ea, eb = pair[2], pair[3]
        key = tuple(sorted((
            bare_name(ea.get("name") or "").lower(),
            bare_name(eb.get("name") or "").lower(),
        )))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(pair)
        if len(uniq) >= max_pairs:
            break
    return uniq
