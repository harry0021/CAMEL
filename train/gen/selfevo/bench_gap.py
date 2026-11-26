"""Val-guided extraction of count_far, between, and act_after MCQs from ST-KG graphs.

Uses stored event_cards.json and graph.json:
- count_far: same counts, with wide-margin numeric distractors (|delta| >= 3)
  balanced above and below the gold count.
- between: intermediate event interpolation along a 3-hop chronological chain.
- act_after: cross-event identity walk + directed acts_on interaction in the later event.

When ``--rsi`` / ``--val`` is provided, per-video extraction caps are dynamically
scaled by each family's validation deficit w_f = max(0.05, 1 - acc_f).

    python3 -m selfevo.bench_gap --root o3=/path/to/graphs --rsi /path/to/val_guidance.json --out questions.jsonl
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import (
    MAX_ACT_AFTER_TASKS,
    MAX_BETWEEN_TASKS,
    MAX_COUNT_FAR_TASKS,
    REPO_ROOT,
)
from .graph import count_groups, event_phrase
from .masks import normalize_question
from .text import answers_match, content_overlap

LETTERS = "ABCD"
INSTRUCTION = "Answer with only one letter: A, B, C, or D."
TRAIN_ROOTS = (
    ("o3", REPO_ROOT / "outputs" / "gen-o3-600" / "Qwen3-VL-8B-Instruct"),
)
VAL_ROOTS = (
    ("o3", REPO_ROOT / "outputs" / "gen-o3-200" / "Qwen3-VL-8B-Instruct"),
)
OUT = REPO_ROOT / "outputs" / "gap-bench" / "questions.jsonl"
VAL_OUT = REPO_ROOT / "outputs" / "gap-bench" / "val_questions.jsonl"
DEFAULT_PER_VIDEO = {
    "count_far": MAX_COUNT_FAR_TASKS,
    "between": MAX_BETWEEN_TASKS,
    "act_after": MAX_ACT_AFTER_TASKS,
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip()).rstrip(".")


def _mcq(stem: str, gold: str, distractors: Sequence[str], letter: str) -> Dict[str, Any]:
    dist = []
    seen = {gold.strip().lower()}
    for raw in distractors:
        item = _norm(raw)
        if not item or item.lower() in seen:
            continue
        seen.add(item.lower())
        dist.append(item)
        if len(dist) == 3:
            break
    if len(dist) < 3 or letter not in LETTERS:
        return {}
    choices = list(dist)
    choices.insert(LETTERS.index(letter), gold.strip())
    lines = [normalize_question(stem).rstrip("? ") + "?", "Options:"]
    for i, choice in enumerate(choices):
        lines.append(f"{LETTERS[i]}. {choice}")
    return {
        "question": "\n".join(lines),
        "choices": choices,
        "gold": gold.strip(),
        "letter": letter,
        "answer": letter,
    }


def _count_distractors(n: int) -> List[str]:
    """Numbers at least 3 away from n (with both smaller and larger values when n >= 5)."""
    pool: List[int] = []
    for delta in (3, 4, 5, 6, 8):
        if n - delta >= 2:
            pool.append(n - delta)
        pool.append(n + delta)
    for extra in (2, 3, 4, 8, 10, 12):
        if extra >= 2 and abs(extra - n) >= 3:
            pool.append(extra)
    out: List[str] = []
    seen = set()
    for value in pool:
        if value < 2 or abs(value - n) < 3 or str(value) in seen:
            continue
        seen.add(str(value))
        out.append(str(value))
    smaller = [x for x in out if int(x) <= n - 3]
    larger = [x for x in out if int(x) >= n + 3]
    picked: List[str] = []
    if smaller:
        picked.append(smaller[0])
    if larger:
        picked.append(larger[0])
    for item in out:
        if item not in picked:
            picked.append(item)
        if len(picked) >= 3:
            break
    return picked[:3]


def _phrases(graph: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    seen = set()
    for group in graph.get("order_groups") or []:
        for phrase in group.get("phrases") or []:
            text = _norm(phrase)
            if text and text.lower() not in seen:
                seen.add(text.lower())
                found.append(text)
    return found


def count_far_tasks(graph: Dict[str, Any], cards: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tasks = []
    groups = graph.get("count_groups") or []
    if not groups:
        groups = [
            {"label": label, "n": n, "scene": (card.get("scene") or "")}
            for card, label, n in count_groups(cards)
        ]
    for group in groups:
        if isinstance(group, (list, tuple)) and len(group) >= 3:
            label, n = group[1], int(group[2])
            scene = ""
        else:
            label = str(group.get("label") or "")
            n = int(group.get("n") or 0)
            scene = _norm(group.get("scene") or "")
        if n < 2 or not label:
            continue
        if scene:
            stem = f"How many {label} are shown at the {scene}"
        else:
            stem = f"How many {label} are shown"
        built = _mcq(stem, str(n), _count_distractors(n), "A")
        if not built:
            continue
        built["family"] = "count_far"
        tasks.append(built)
    return tasks


def between_tasks(graph: Dict[str, Any], cards: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tasks = []
    card_by_id = {str(c.get("id") or ""): c for c in cards if c.get("id")}
    for group in graph.get("order_groups") or []:
        seq = [_norm(p) for p in (group.get("phrases") or []) if _norm(p)]
        cids = [str(cid) for cid in (group.get("cards") or []) if cid]
        if len(seq) < 3 or len(cids) < 3:
            continue
        first_card = card_by_id.get(cids[0])
        last_card = card_by_id.get(cids[-1])
        if not first_card or not last_card:
            continue
        span_first = first_card.get("span") or [0.0, 0.0]
        span_last = last_card.get("span") or [0.0, 0.0]
        t0_e1 = float(span_first[0])
        t1_e3 = float(span_last[1])
        gold = seq[1]
        stem = f"What happens between {seq[0]} and {seq[-1]}"
        chain_phrases = list(seq)
        dist: List[str] = []
        for card in cards:
            cid = str(card.get("id") or "")
            if cid in cids:
                continue
            sp = card.get("span") or [0.0, 0.0]
            ct0, ct1 = float(sp[0]), float(sp[1])
            # Strictly outside [t0(E1), t1(E3)]
            if not (ct1 <= t0_e1 or ct0 >= t1_e3):
                continue
            for cand in (event_phrase(card), _norm(card.get("sentence") or "")):
                cand = _norm(cand)
                if not cand:
                    continue
                if any(
                    cand.lower() == p.lower()
                    or answers_match(cand, p)
                    or content_overlap(cand, p) >= 0.65
                    for p in chain_phrases + dist
                ):
                    continue
                dist.append(cand)
                break
        built = _mcq(stem, gold, dist, "A")
        if not built:
            continue
        built["family"] = "between"
        tasks.append(built)
    return tasks


def act_after_tasks(graph: Dict[str, Any]) -> List[Dict[str, Any]]:
    """After an earlier role, the later card's stored action on an object."""
    rels = graph.get("relation_triples") or []
    by_card: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    predicates: List[str] = []
    for rel in rels:
        by_card[str(rel.get("card_id") or "")].append(rel)
        pred = _norm(rel.get("predicate") or "")
        obj = _norm(rel.get("object") or "")
        if pred and obj:
            predicates.append(f"{pred} the {obj}")
    tasks = []
    for pair in graph.get("later_pairs") or []:
        name = _norm(pair.get("name") or "")
        early = _norm(pair.get("early_role") or "")
        late_id = str(pair.get("late_card") or "")
        if not name or not early:
            continue
        for rel in by_card.get(late_id) or []:
            subj = _norm(rel.get("subject") or "")
            if name.lower() not in subj.lower() and subj.lower() not in name.lower():
                continue
            pred = _norm(rel.get("predicate") or "")
            obj = _norm(rel.get("object") or "")
            if not pred or not obj:
                continue
            gold = f"{pred} the {obj}"
            stem = f"After the {name} {early}, what do they do to the {obj}"
            dist = [p for p in predicates if p.lower() != gold.lower()]
            built = _mcq(stem, gold, dist, "A")
            if not built:
                continue
            built["family"] = "act_after"
            tasks.append(built)
            break
    return tasks


def _assign_letters(tasks: List[Dict[str, Any]]) -> None:
    cursor: Dict[str, int] = defaultdict(int)
    for task in tasks:
        fam = task["family"]
        letter = LETTERS[cursor[fam] % 4]
        cursor[fam] += 1
        built = _mcq(
            task["question"].split("\nOptions:")[0],
            task["gold"],
            [c for c in task["choices"] if c != task["gold"]],
            letter,
        )
        if built:
            task.update(built)


def tasks_for_video(
    graph: Dict[str, Any],
    cards: Sequence[Dict[str, Any]],
    per_video: Dict[str, int] | None = None,
) -> List[Dict[str, Any]]:
    caps = dict(DEFAULT_PER_VIDEO)
    if per_video:
        caps.update(per_video)
    made = count_far_tasks(graph, cards)[: max(0, int(caps.get("count_far", 2)))]
    made += between_tasks(graph, cards)[: max(0, int(caps.get("between", 2)))]
    made += act_after_tasks(graph)[: max(0, int(caps.get("act_after", 2)))]
    return made


def _parse_roots(raw: Sequence[str]) -> List[tuple]:
    roots = []
    for item in raw:
        if "=" not in item:
            raise SystemExit(f"--root expects source=path, got {item}")
        source, path = item.split("=", 1)
        roots.append((source.strip(), Path(path)))
    return roots


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Build gap questions from existing ST-KG graphs (val-guided)")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument(
        "--root", action="append", default=[],
        help="source=graph_dir, repeatable.",
    )
    parser.add_argument(
        "--out", default="",
        help="jsonl path. Default is outputs/gap-bench/questions.jsonl or val_questions.jsonl.",
    )
    parser.add_argument(
        "--rsi", "--val", "--val-guidance", dest="rsi", default="",
        help="val_guidance.json or result_aligned.jsonl to guide per-video extraction caps",
    )
    parser.add_argument("--max-count-far", type=int, default=0)
    parser.add_argument("--max-between", type=int, default=0)
    parser.add_argument("--max-act-after", type=int, default=0)
    args = parser.parse_args()

    per_video = dict(DEFAULT_PER_VIDEO)
    if args.rsi:
        from .rsi_from_val import load_or_compute_guidance
        guidance = load_or_compute_guidance(args.rsi)
        flags = guidance.get("next_generation_flags") or {}
        if "max_count_far" in flags:
            per_video["count_far"] = int(flags["max_count_far"])
        if "max_between" in flags:
            per_video["between"] = int(flags["max_between"])
        if "max_act_after" in flags:
            per_video["act_after"] = int(flags["max_act_after"])
    if args.max_count_far > 0:
        per_video["count_far"] = args.max_count_far
    if args.max_between > 0:
        per_video["between"] = args.max_between
    if args.max_act_after > 0:
        per_video["act_after"] = args.max_act_after

    print(f"# bench_gap per-video extraction caps: {per_video}")

    if args.root:
        roots = _parse_roots(args.root)
    else:
        roots = TRAIN_ROOTS if args.split == "train" else VAL_ROOTS
    if args.out:
        out = Path(args.out)
    else:
        out = OUT if args.split == "train" else VAL_OUT
    rows: List[Dict[str, Any]] = []
    for source, root in roots:
        if not root.is_dir():
            raise SystemExit(f"missing {root}")
        for uid_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            graph_path = uid_dir / "graph.json"
            cards_path = uid_dir / "event_cards.json"
            meta_path = uid_dir / "meta.json"
            if not graph_path.is_file() or not cards_path.is_file():
                continue
            graph = json.loads(graph_path.read_text())
            cards = json.loads(cards_path.read_text())
            meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
            video = str(meta.get("video_path") or "")
            for task in tasks_for_video(graph, cards, per_video=per_video):
                task["source"] = source
                task["video_uid"] = uid_dir.name
                task["video_path"] = video
                rows.append(task)
    _assign_letters(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    fam = Counter(r["family"] for r in rows)
    let = Counter((r["family"], r["letter"]) for r in rows)
    print(f"wrote {out} n={len(rows)}")
    print("family", dict(fam))
    for family in ("count_far", "between", "act_after"):
        parts = " ".join(f"{ch}:{let[(family, ch)]}" for ch in LETTERS)
        print(f"  {family} letters {parts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
