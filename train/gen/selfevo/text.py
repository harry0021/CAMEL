"""Tiny string helpers. Not an identity system."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10",
}
_COLORS = {
    "black", "white", "grey", "gray", "blue", "green", "brown", "red",
    "orange", "purple", "yellow", "pink", "dark", "light",
}
_CLOTHES = {
    "shirt", "jacket", "coat", "hoodie", "sweater", "pants", "dress",
    "hat", "cap", "shoes", "bag", "backpack", "glasses", "onesie",
    "outfit", "top", "vest", "suit", "skirt", "shorts", "blazer",
}
# Coarse garment buckets so "grey shirt" and "grey sweater" are compatible
# (same worn slot, same color) without a per-video wardrobe lexicon.
_CLOTHES_BUCKET = {
    "shirt": "upperwear", "sweater": "upperwear", "hoodie": "upperwear",
    "top": "upperwear", "jacket": "upperwear", "coat": "upperwear",
    "vest": "upperwear", "blazer": "upperwear", "onesie": "upperwear",
    "outfit": "upperwear", "suit": "upperwear",
    "pants": "lowerwear", "skirt": "lowerwear", "shorts": "lowerwear",
    "hat": "headwear", "cap": "headwear",
    "shoes": "footwear",
    "bag": "carried", "backpack": "carried",
}
_PERSON = {
    "person", "people", "man", "men", "woman", "women", "guy", "girl",
    "boy", "boys", "lady", "someone", "baby", "infant", "child", "children",
    "kid", "kids", "adult",
}
_ANIMAL = {"cat", "dog", "bird", "horse", "fish", "rabbit", "kitten", "puppy"}
_KIND_NOUNS = _PERSON | _ANIMAL
_HEAD_SKIP = {
    "the", "a", "an", "in", "on", "of", "with", "and", "to", "from", "at", "by",
}
_ASK_RE = re.compile(
    r"^(what|who|whom|whose|where|when|why|which|how many|how much|how)\b", re.I,
)
_CLOCK_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}|\d+(?:\.\d+)?\s*(?:s|sec|secs|second|seconds)|t\s*=\s*\d+(?:\.\d+)?)\b",
    re.I,
)
_GRAPH_ID_RE = re.compile(
    r"\b(?:ev\d{2,}|c\d{3}|event\s*\d+|clip\s*[ab12]|first\s+event|"
    r"second\s+event|the\s+graph)\b",
    re.I,
)


def alias(tok: str) -> str:
    t = (tok or "").lower()
    return "grey" if t == "gray" else t


def words(text: str) -> List[str]:
    return [alias(t) for t in re.findall(r"[a-z0-9]+", (text or "").lower())]


def norm(text: str) -> str:
    toks = words(text)
    while toks and toks[0] in {"the", "a", "an", "he", "she", "they", "it", "his", "her"}:
        toks = toks[1:]
    return " ".join(toks)


def as_number(text: str) -> Optional[str]:
    toks = words(text)
    if len(toks) == 1 and toks[0].isdigit():
        return toks[0]
    if len(toks) == 1 and toks[0] in _NUMBER_WORDS:
        return _NUMBER_WORDS[toks[0]]
    mapped = [_NUMBER_WORDS.get(t, t) for t in toks]
    digits = [t for t in mapped if t.isdigit()]
    if len(digits) == 1 and len(mapped) <= 3:
        return digits[0]
    return None


_ANS_STOP = {
    "the", "a", "an", "on", "of", "to", "for", "with", "at", "by", "from",
    "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "he", "she", "they", "it", "his", "her", "their", "them",
    "this", "that", "these", "those", "who", "what", "where", "which",
    "how", "does", "do", "did", "after", "before", "while", "during",
    "in", "into", "onto",
}
_MODIFIERS = _COLORS | {
    "chopped", "sliced", "minced", "diced", "stuffed", "small", "large",
    "hot", "cold", "soft", "hard",
}


def stem(tok: str) -> str:
    t = alias(tok)
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ging") and len(t) > 6:
        return t[:-3] + "e"
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("es") and len(t) > 4:
        base = t[:-2]
        return base if base.endswith(("s", "x", "z")) or t.endswith("sses") else t[:-1]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        return t[:-1]
    return t


def content_tokens(text: str) -> List[str]:
    out: List[str] = []
    for tok in words(text):
        if tok in _ANS_STOP or (len(tok) == 1 and not tok.isdigit()):
            continue
        out.append(stem(tok))
    return out


def _and_list_conflict(a: str, b: str) -> bool:
    if not re.search(r"\band\b", f"{a} {b}", re.I):
        return False
    ca, cb = set(content_tokens(a)), set(content_tokens(b))
    extra = (ca | cb) - (ca & cb)
    extra -= {stem(m) for m in _MODIFIERS} | _MODIFIERS
    return bool(extra) and max(len(ca), len(cb)) >= 2


def answers_match(a: str, b: str) -> bool:
    """Paraphrase-tolerant on location/inflection; not on a different verb or extra item."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return False
    da, db = as_number(a), as_number(b)
    if da is not None and da == db:
        return True
    if _and_list_conflict(a, b):
        return False
    if na == nb or na in nb or nb in na:
        return True
    ca, cb = content_tokens(a), content_tokens(b)
    if not ca or not cb:
        return False
    sa, sb = set(ca), set(cb)
    if sa == sb:
        return True
    if jaccard(sa, sb) >= 0.5:
        return True
    if ca[0] == cb[0] and len(sa & sb) >= 2:
        return True
    return False


def answer_restates_referring(answer: str, name: str) -> bool:
    """True if the answer is already how the entity is named (onesie / onesie)."""
    if not answer or not name:
        return False
    ans = set(content_tokens(answer))
    nam = set(content_tokens(name))
    if ans and ans <= nam:
        return True
    wa, wn = worn(answer), worn(name)
    return bool(wa and wn and set(wa) & set(wn))


def _stems_related(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) >= 2 and len(b) >= 2 and (a.startswith(b) or b.startswith(a)):
        return True
    return False


def answer_echoes_question(question: str, answer: str) -> bool:
    if as_number(answer) is not None:
        return False
    qa = set(content_tokens(answer))
    qq = set(content_tokens(question))
    if not qa:
        return False
    if qa <= qq:
        return True
    return all(any(_stems_related(a, q) for q in qq) for a in qa)


def is_ask(text: str) -> bool:
    return bool(_ASK_RE.match((text or "").strip()))


def is_question(text: str) -> bool:
    q = (text or "").strip()
    if not q.endswith("?"):
        return False
    body = q.rstrip("?").strip()
    if is_ask(body):
        return True
    parts = [p.strip() for p in re.split(r"[.!?]\s+", body) if p.strip()]
    if parts and is_ask(parts[-1]):
        return True
    return bool(re.search(r",\s*(what|who|where|which|how)\b", q, re.I))


_VAGUE_Q_RE = re.compile(
    r"(what\s+happens\b|what\s+is\s+happening\b|"
    r"what\s+does\s+(he|she|it|the\s+\w+)\s+do(\s+next)?\s*\??$|"
    r"what\s+is\s+(he|she|it|the\s+\w+)\s+doing\s*\??$|"
    r"\bin the video\b|\bin this clip\b)",
    re.I,
)


def vague_question(text: str) -> bool:
    """True only if the question names no detail to look up (not a style ban)."""
    return bool(_VAGUE_Q_RE.search((text or "").strip()))


_AFFECT_RE = re.compile(
    r"^(he|she|they|it)\s+|"
    r"^(smiles|laughs|cries|sleeps|looks around)( and \w+)?$",
    re.I,
)
_LIGHT_ANS_RE = re.compile(
    r"^(sits|lies|stands|looks|gets|helps)\s*(up|down|around|nearby|in|on)?$",
    re.I,
)


def concrete_answer(text: str) -> bool:
    a = re.sub(r"\s+", " ", (text or "").strip()).strip(" .")
    if not a or len(a.split()) > 6:
        return False
    if _LIGHT_ANS_RE.match(a):
        return False
    if _AFFECT_RE.match(a) and len(a.split()) <= 3:
        return False
    return True


_GARMENT_STEMS = {stem(w) for w in _CLOTHES}
_PERSON_STEMS = {stem(w) for w in _PERSON}
_ANIMAL_STEMS = {stem(w) for w in _ANIMAL}
_PLACE_WORDS = {
    "room", "kitchen", "hallway", "corridor", "office", "street", "road",
    "beach", "field", "yard", "garden", "deck", "stage", "table", "bed",
    "floor", "ground", "wall", "outside", "inside", "indoors", "outdoors",
    "cafeteria", "restaurant", "kitchenette", "bathroom", "bedroom", "hall",
    "platform", "rooftop", "roof", "car", "vehicle", "boat", "rig",
}
_PLACE_STEMS = {stem(w) for w in _PLACE_WORDS}
_PLACE_PREP_RE = re.compile(r"^(?:on|in|at|near|inside|outside|under|behind|next)\b", re.I)


_ING_NOUNS = {
    "pudding", "building", "clothing", "ceiling", "morning", "evening",
    "painting", "drawing", "railing", "wedding", "string", "ring", "king",
    "spring", "swing", "wing", "thing", "meeting", "opening", "seating",
}
# Finite present-tense verbs a VLM writes for a role ("waits for a train").
_VERB_STEMS = {
    "wait", "board", "walk", "run", "sit", "stand", "hold", "carry", "look",
    "talk", "speak", "eat", "drink", "open", "close", "enter", "leave",
    "watch", "play", "work", "move", "turn", "pick", "put", "take", "give",
    "point", "reach", "climb", "jump", "throw", "catch", "push", "pull",
    "wash", "cut", "cook", "serve", "clean", "wipe", "check", "read",
    "write", "drive", "ride", "step", "lean", "kneel", "wave", "smile",
}


def _is_action_head(head: str, n_tokens: int) -> bool:
    """True if the leading token reads as a verb rather than a noun."""
    if head in _ING_NOUNS:
        return False
    if head.endswith("ing") and len(head) > 4:
        # -ing is a verb by default; the noun exceptions are listed above.
        return True
    base = head[:-1] if head.endswith("s") and not head.endswith("ss") else head
    if base in _VERB_STEMS and n_tokens >= 2:
        return True
    return False


def answer_type(text: str) -> str:
    """Coarse semantic class of a candidate answer.

    Used only to keep MCQ distractors in the same class as the gold answer.
    A question asking what someone WEARS must not be surrounded by three
    action phrases, or the grammatical type alone gives the answer away.
    Deliberately coarse and vocabulary-light: buckets are number, color,
    garment, person, animal, place, action, other.
    """
    raw = re.sub(r"\s+", " ", str(text or "").strip()).strip(" .")
    if not raw:
        return "other"
    if as_number(raw) is not None:
        return "number"
    toks = words(raw)
    if not toks:
        return "other"
    stems = {stem(t) for t in toks}
    # An order answer such as "1, 2, 3" is its own class.
    if re.fullmatch(r"[\d\s,]+", raw):
        return "sequence"
    head = toks[0]
    # Head verb wins: "walking outside" is an action, not a place. A bare
    # -ing noun ("pudding", "building") is not a verb, so a second token or
    # a known verb stem is required before calling it an action.
    if _is_action_head(head, len(toks)):
        return "action"
    # Head noun wins over a modifier: "man in black shirt" is a person.
    head_stem = stem(head)
    if head_stem in _PERSON_STEMS:
        return "person"
    if head_stem in _ANIMAL_STEMS:
        return "animal"
    if head_stem in _GARMENT_STEMS:
        return "garment"
    if _PLACE_PREP_RE.match(raw) or (stems & _PLACE_STEMS):
        return "place"
    if stems & _GARMENT_STEMS:
        return "garment"
    if stems & _PERSON_STEMS:
        return "person"
    if stems & _ANIMAL_STEMS:
        return "animal"
    if len(toks) == 1 and set(toks) <= _COLORS:
        return "color"
    if len(toks) >= 2 and toks[0] in _COLORS:
        return "color"
    return "other"


def same_answer_type(a: str, b: str) -> bool:
    """True if two candidate answers read as the same kind of thing."""
    ta, tb = answer_type(a), answer_type(b)
    if ta == tb:
        return True
    # color and garment are interchangeable enough as distractors
    return {ta, tb} <= {"color", "garment"}


def surface_forms(mention: str) -> List[str]:
    raw = re.sub(r"^(the|a|an)\s+", "", (mention or "").strip(), flags=re.I)
    raw = re.sub(r"\s+", " ", raw)
    if len(raw) < 3:
        return []
    forms = {raw}
    for person in ("person", "man", "woman", "guy", "girl"):
        forms.add(re.sub(
            r"^(person|man|woman|guy|girl)\b", person, raw, flags=re.I,
        ))
    return sorted(forms, key=len, reverse=True)


def referring_forms(mention: str) -> List[str]:
    """Long form plus the first content word, so a short mention in the question still matches."""
    forms = surface_forms(mention)
    skip = {"in", "on", "of", "with", "and"} | _COLORS
    for tok in words(mention):
        if tok not in skip and len(tok) >= 3:
            forms.append(tok)
            break
    out = []
    seen = set()
    for form in sorted(forms, key=len, reverse=True):
        key = form.lower()
        if key in seen or len(form) < 3:
            continue
        seen.add(key)
        out.append(form)
    return out


def appearance_conflict(a: str, b: str) -> bool:
    if clothing_conflict(a, b):
        return True
    ca = set(words(a)) & _COLORS
    cb = set(words(b)) & _COLORS
    return bool(ca and cb and not (ca & cb))


def name_content(name: str) -> Set[str]:
    """Stemmed content tokens, so a name is not treated as a different
    individual just because a suffix or a synonym in a shared bucket differs
    (tattoo/tattooed/tattoos; shirt/sweater/top same color)."""
    skip = {"in", "on", "of", "with", "and", "the", "a", "an"} | _COLORS
    out = set()
    for t in words(name):
        if t in skip or len(t) <= 2:
            continue
        out.add(stem(t))
        bucket = _CLOTHES_BUCKET.get(t)
        if bucket:
            out.add(bucket)
    return out


_BODYPART_ONLY_RE = re.compile(
    r"^(a\s+pair\s+of\s+|the\s+|an?\s+)*(hand|hands|arm|arms|leg|legs|foot|feet)$",
    re.I,
)


def is_bodypart_placeholder(name: str) -> bool:
    """True for a bare body-part mention with no other individuating word.

    A VLM sometimes names a POV entity "a pair of hands" instead of a
    person. That is not a second individual to compare against anyone.
    """
    return bool(_BODYPART_ONLY_RE.match((name or "").strip()))


_BODYPART_HEAD = {
    "hand", "hands", "arm", "arms", "leg", "legs", "foot", "feet",
}


def is_bodypart_head(name: str) -> bool:
    """True if the referring head is a body part ('hand with a spoon').

    Used by first-pairs so a close-up hand is not a second person next to
    the cook. A name that only mentions a body part later ('man with
    tattooed hands') is not this.
    """
    if is_bodypart_placeholder(name):
        return True
    toks = [t for t in words(name) if t not in {"the", "a", "an", "pair", "of"}]
    return bool(toks) and toks[0] in _BODYPART_HEAD


COLOR_WORDS = frozenset(_COLORS)


def individuating_tokens(name: str) -> Set[str]:
    """Stemmed content tokens WITHOUT stripping color.

    Unlike name_content (used where color is judged separately via
    appearance_conflict), this keeps color: "white pants" vs "yellow
    pants" must stay distinct, or two climbers who differ only by pants
    color would look like the same bag of words.
    """
    skip = {"in", "on", "of", "with", "and", "the", "a", "an"}
    out = set()
    for t in words(name):
        if t in skip or len(t) <= 2:
            continue
        out.add(stem(t))
        bucket = _CLOTHES_BUCKET.get(t)
        if bucket:
            out.add(bucket)
    return out


def lacks_individuating_content(name_a: str, name_b: str) -> bool:
    """True if one name's content is a subset of the other's (or equal).

    Generic, not scene-specific: "the raccoons" vs "raccoon near tree" is a
    subset, not a second individual; "white pants" vs "yellow pants" is not
    (color kept, so this is not the color-blind name_content).
    """
    ca, cb = individuating_tokens(name_a), individuating_tokens(name_b)
    if not ca or not cb:
        return True
    return ca <= cb or cb <= ca


def kind_stems() -> Set[str]:
    """Closed kind nouns already used by kind_of / is_bare_kind_name."""
    return set(_KIND_NOUNS) | {stem(t) for t in _KIND_NOUNS}


def distinctive_name_tokens(name: str) -> Set[str]:
    """Identity evidence in a name after kind nouns and garment slots are removed.

    'man' / 'person' / 'jacket' are not enough to say two mentions are the
    same individual. Color is already stripped by name_content; shared color
    is judged via worn().
    """
    toks = name_content(name) - kind_stems()
    clothes = set(_CLOTHES) | {stem(t) for t in _CLOTHES} | set(_CLOTHES_BUCKET.values())
    return toks - clothes


def is_bare_kind_name(name: str) -> bool:
    """True if the name is only a type noun (person/man/dog), no extra content.

    Closed class already used by kind_of, not a per-video list. "the person"
    is a hypernym of a clothed description; "woman" vs "man" are both bare
    and can still be two individuals.
    """
    toks = [t for t in words(name) if t not in {"the", "a", "an"} and len(t) > 1]
    if not toks:
        return False
    return all(t in _KIND_NOUNS or stem(t) in _KIND_NOUNS for t in toks)


_GENERIC_PERSON = {"person", "people", "someone", "somebody"}


def is_generic_person_name(name: str) -> bool:
    """Crowd or untyped 'person' — not an O3O individual.

    'man' / 'woman' can still be two people. 'people' and 'the person' cannot.
    """
    toks = [t for t in words(name) if t not in {"the", "a", "an"} and len(t) > 1]
    if not toks:
        return False
    return all(t in _GENERIC_PERSON or stem(t) in _GENERIC_PERSON for t in toks)


def one_name_is_bare_kind(name_a: str, name_b: str) -> bool:
    """True if exactly one side is a type noun and the other is specific."""
    return is_bare_kind_name(name_a) != is_bare_kind_name(name_b)


def object_class_stem(name: str) -> str:
    """English NP head: last content token after articles/prepositions/colors.

    Syntax, not a per-video list: 'white pants' and 'yellow pants' share
    pants; 'the menu' and 'the roasted bird' do not.
    """
    toks = []
    for t in words(name):
        if t in _HEAD_SKIP or t in _COLORS or len(t) <= 2:
            continue
        toks.append(t)
    if not toks:
        return ""
    return stem(toks[-1])


def same_object_class(name_a: str, name_b: str) -> bool:
    ha, hb = object_class_stem(name_a), object_class_stem(name_b)
    return bool(ha) and ha == hb


def mention_regex(form: str) -> str:
    toks = [t for t in (form or "").split() if t]
    if not toks:
        return ""
    bits = [r"(?:(?:the|a|an)\s+)?" + re.escape(toks[0])]
    fill = {"in", "on", "of", "with", "and"}
    for tok in toks[1:]:
        if tok.lower() in fill:
            bits.append(re.escape(tok))
        else:
            bits.append(r"(?:(?:the|a|an)\s+)?" + re.escape(tok))
    return r"\b" + r"\s+".join(bits) + r"\b"


def has_clock(text: str) -> bool:
    return bool(_CLOCK_RE.search(text or ""))


_OVERLAY_Q_RE = re.compile(
    r"\b("
    r"title card|title screen|end credits|opening credits|"
    r"on-?screen text|on-?screen title|"
    r"what (does|do) the (text|sign|caption|subtitle|title|heading|banner) (say|read)|"
    r"what (text|words) (is|are) (on|written on|shown on)|"
    r"what (is|are) written on|"
    r"according to the (caption|subtitle|on-?screen text|banner)"
    r")\b",
    re.I,
)
_FRAME_META_RE = re.compile(
    r"\b("
    r"first frame|last frame|opening frame|closing frame|"
    r"these frames show|the frames show|"
    r"in this (clip|window|segment)|"
    r"at the (start|end) of the (frames|clip|window)"
    r")\b",
    re.I,
)
_SCENE_CUT_RE = re.compile(
    r"\b("
    r"the scene cuts|then cuts to|cutting to|cuts to (show|reveal)|"
    r"the camera (cuts|switches) to|the video cuts to"
    r")\b",
    re.I,
)


def looks_like_overlay_question(text: str) -> bool:
    """True if the question is reading titles/credits, not a visual fact."""
    return bool(_OVERLAY_Q_RE.search(text or ""))


def looks_like_frame_meta(text: str) -> bool:
    """True if the text talks about frame index instead of one scene."""
    return bool(_FRAME_META_RE.search(text or ""))


def looks_like_scene_cut(text: str) -> bool:
    """True if the sentence itself describes a cut to another setting."""
    return bool(_SCENE_CUT_RE.search(text or ""))


def looks_like_overlay_answer(answer: str) -> bool:
    """True if the answer is a quoted slogan/title rather than a fact.

    Generic shape check, not a video-specific word list: several
    capitalized words in a row (a banner/title/caption), which a looker
    reads off one frame rather than reasoning about.
    """
    a = (answer or "").strip()
    words_raw = [w for w in re.split(r"\s+", a) if w]
    if len(words_raw) < 3:
        return False
    cap_like = sum(1 for w in words_raw if w[:1].isupper() or w.isdigit())
    return cap_like / len(words_raw) >= 0.8


def mention_in_text(name: str, text: str) -> bool:
    q = text or ""
    for form in referring_forms(name):
        if len(form) < 3:
            continue
        if form.lower() in q.lower():
            return True
    return False


def bare_name(name: str) -> str:
    return re.sub(r"^(the|a|an)\s+", "", (name or "").strip(), flags=re.I)


def has_graph_id(text: str) -> bool:
    return bool(_GRAPH_ID_RE.search(text or ""))


def kind_of(name: str, hinted: str = "") -> str:
    hint = (hinted or "").lower().strip()
    if hint in {"person", "people", "human"}:
        return "person"
    if hint in {"animal", "cat", "dog"} or hint in _ANIMAL:
        return "animal"
    if hint in {"object", "item", "thing"}:
        return "object"
    toks = set(words(name))
    if toks & _ANIMAL:
        return "animal"
    if toks & _PERSON:
        return "person"
    return "object"


def worn(name: str) -> Dict[str, Set[str]]:
    """Garment slot (bucketed, e.g. shirt/sweater/top -> upperwear) -> colors seen."""
    toks = words(name)
    out: Dict[str, Set[str]] = {}
    for i, tok in enumerate(toks):
        if tok not in _CLOTHES:
            continue
        colors = {
            toks[j] for j in range(max(0, i - 2), i) if toks[j] in _COLORS
        }
        slot = _CLOTHES_BUCKET.get(tok, tok)
        out.setdefault(slot, set()).update(colors)
    return out


def clothing_conflict(a: str, b: str) -> bool:
    wa, wb = worn(a), worn(b)
    for item, colors_a in wa.items():
        colors_b = wb.get(item)
        if colors_a and colors_b and not (colors_a & colors_b):
            return True
    return False


def content_overlap(a: str, b: str) -> float:
    skip = {"the", "a", "an", "in", "on", "of", "and", "to", "with"}
    sa = {t for t in words(a) if t not in skip}
    sb = {t for t in words(b) if t not in skip}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


_WEAK_ROLE_RE = re.compile(
    r"^(stands|sits|appears|is|looks)\s+(nearby|there|visible|around|on screen)\b",
    re.I,
)


def looks_like_role(role: str, min_words: int, max_words: int) -> bool:
    text = re.sub(r"\s+", " ", (role or "").strip()).strip(" .,;")
    if not text or "," in text or " then " in f" {text.lower()} ":
        return False
    if re.search(r"\band\b", text):
        return False
    if _WEAK_ROLE_RE.match(text):
        return False
    n = len(text.split())
    if n < min_words or n > max_words:
        return False
    head = words(text)[:1]
    if not head:
        return False
    tok = head[0]
    return tok not in {
        "the", "a", "an", "person", "man", "woman", "someone",
        "gets", "is", "was", "were", "being", "been",
    }


def lock_phrase(role: str) -> str:
    """English relative clause. Participles need an auxiliary; that is syntax, not a word bank."""
    r = re.sub(r"\s+", " ", (role or "").strip()).strip(" .,;")
    if not r:
        return ""
    head = (words(r) or [""])[0]
    if len(head) > 3 and head.endswith("ing"):
        return f"the one who is {r}"
    return f"the one who {r}"


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
