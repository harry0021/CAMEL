"""Export the frozen diagnostic validation set D_val on the 200 Open-o3-Video clips
in a caller-supplied validation video list.

8 core motif families come from the ST-KG graphs; 3 multi-hop families
(count_far, between, act_after) come from the 0-frame blind-probed accepted file.
Selects one question per (video, family), levels family sizes where the pool
allows, balances options A-D within each family, and shuffles.

    python3 -m selfevo.export_o3_val --graphs DIR --gap ACCEPTED.jsonl --out data/selfevo_val_o3.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

from .config import HERE, PIPELINE_VERSION
from .video import resolve_video_path

NEW_FAMS = ("between", "count_far", "act_after")
WEAK_FAMS = ("count", "first", "order", "change")
LATER_FAM = "later"
AB_FAMS = ("detail", "relation", "with")
SKIP_FAMS = {"gist", "cause"}
TRAIN_FAMS = set(WEAK_FAMS) | {LATER_FAM} | set(AB_FAMS)
LETTERS = "ABCD"
SAMPLE_SEED = "selfevo-train-1.31"
SHUFFLE_SEED = "selfevo-train-shuffle-1.34"
SEED = "selfevo-val-o3-200"
LEVEL_MIN = 20
VL8B_THINK_INSTRUCTION = (
    "Respond in exactly this format:\n"
    "Analyze: <a brief analysis of the video>\n"
    "Answer: X"
)
_OPTIONS_HEAD = re.compile(r"(?i)(?:\r?\n)+\s*Options\s*:")
_LETTER_RE = re.compile(r"(?<![A-Z])([A-D])(?![A-Z])")


def stable_key(*parts: str) -> str:
    blob = SAMPLE_SEED + "|" + "|".join(str(p) for p in parts)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()


def letter_of(rec: Dict[str, Any]) -> str:
    raw = str(rec.get("answer") or "").strip().upper()
    found = _LETTER_RE.findall(raw)
    if found:
        return found[-1]
    gold = str(rec.get("gold") or "").strip()
    choices = rec.get("choices") or []
    if isinstance(choices, list):
        for i, opt in enumerate(choices[:4]):
            if str(opt).strip() == gold:
                return LETTERS[i]
    found_g = _LETTER_RE.findall(gold.upper())
    return found_g[-1] if found_g else ""


def is_train_mcq(rec: Dict[str, Any]) -> bool:
    if rec.get("ok") is not True:
        return False
    fam = str(rec.get("family") or "")
    if fam in SKIP_FAMS or fam not in TRAIN_FAMS:
        return False
    choices = rec.get("choices")
    if not isinstance(choices, list) or len(choices) < 4:
        return False
    return bool(letter_of(rec))


def rewrite_question_options(question: str, choices: Sequence[str]) -> str:
    stem = str(question or "")
    match = _OPTIONS_HEAD.search(stem)
    if match:
        stem = stem[: match.start()]
    stem = stem.rstrip()
    lines = [stem, "Options:"]
    for i, choice in enumerate(list(choices)[:4]):
        lines.append(f"{LETTERS[i]}. {choice}")
    return "\n".join(lines)


def remap_item_letter(item: Dict[str, Any], target: str) -> Dict[str, Any]:
    out = dict(item)
    target = (target or "").strip().upper()[:1]
    if target not in LETTERS:
        return out
    choices = [str(c) for c in (out.get("choices") or [])[:4]]
    if len(choices) < 4:
        return out
    current = (out.get("letter") or letter_of(out) or "").strip().upper()[:1]
    gold = str(out.get("gold") or "")
    if current in LETTERS:
        gold_text = choices[LETTERS.index(current)]
    elif gold in choices:
        gold_text = gold
    else:
        return out
    src = choices.index(gold_text)
    dst = LETTERS.index(target)
    new = list(choices)
    if src != dst:
        new[src], new[dst] = new[dst], new[src]
    out["choices"] = new
    out["letter"] = target
    out["answer"] = target
    out["gold"] = gold_text
    out["question"] = rewrite_question_options(out.get("question") or "", new)
    return out


def rebalance_family_letters(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = [dict(row) for row in items]
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(out):
        groups[str(row.get("family") or "")].append(i)
    for idxs in groups.values():
        idxs.sort(
            key=lambda i: (
                out[i].get("_key") or "",
                out[i].get("source") or "",
                out[i].get("video_uid") or "",
                out[i].get("tid") or "",
            )
        )
        for k, i in enumerate(idxs):
            out[i] = remap_item_letter(out[i], LETTERS[k % 4])
    return out


def shuffle_train_items(items: Sequence[Dict[str, Any]], seed: str = SHUFFLE_SEED) -> List[Dict[str, Any]]:
    out = list(items)
    blob = f"{seed}|{len(out)}"
    rng = random.Random(int(hashlib.md5(blob.encode("utf-8")).hexdigest()[:16], 16))
    rng.shuffle(out)
    return out


def prepare_export_items(
    items: Sequence[Dict[str, Any]],
    *,
    rebalance: bool = True,
    shuffle: bool = True,
    seed: str = SHUFFLE_SEED,
) -> List[Dict[str, Any]]:
    out = [dict(row) for row in items]
    if rebalance:
        out = rebalance_family_letters(out)
    if shuffle:
        out = shuffle_train_items(out, seed)
    return out


def to_verl_row(
    item: Dict[str, Any],
    index: int,
    split: str = "train",
    instruction: str = VL8B_THINK_INSTRUCTION,
) -> Dict[str, Any]:
    question = str(item.get("question") or "").strip()
    letter = item.get("letter") or letter_of(item)
    family = str(item.get("family") or "")
    bucket = "weak" if family in WEAK_FAMS else "mix"
    return {
        "data_source": "selfevo",
        "prompt": [{
            "role": "user",
            "content": f"<video>\n{question}\n\n{instruction}",
        }],
        "videos": [item["video_path"]],
        "ability": "video_mcq",
        "reward_model": {"style": "rule", "ground_truth": letter},
        "extra_info": {
            "split": split,
            "index": index,
            "answer": letter,
            "gold": str(item.get("gold") or ""),
            "question": question,
            "family": family,
            "bucket": bucket,
            "video_uid": item["video_uid"],
            "tid": item.get("tid") or "",
            "source": item["source"],
            "version": PIPELINE_VERSION,
        },
    }


def _uids(path: Path) -> set:
    return {v["video_uid"] for v in json.loads(path.read_text())["videos"]}


def _valid_video(uid: str, raw_video: str) -> str:
    if not raw_video:
        return ""
    if os.path.isfile(raw_video):
        return os.path.abspath(raw_video)
    resolved = resolve_video_path(uid, video_path=raw_video)
    if resolved and os.path.isfile(resolved):
        return os.path.abspath(resolved)
    return raw_video


def _old_rows(graphs: Path, uids: set) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for uid in sorted(uids):
        uid_dir = graphs / uid
        qpath = uid_dir / "accepted_questions.json"
        if not qpath.is_file():
            qpath = uid_dir / "questions.json"
        if not qpath.is_file():
            continue
        meta_path = uid_dir / "meta.json"
        meta = json.loads(meta_path.read_text() or "{}") if meta_path.is_file() else {}
        video = _valid_video(uid, str(meta.get("video_path") or ""))
        if not video:
            continue
        for rec in json.loads(qpath.read_text() or "[]") or []:
            if not is_train_mcq(rec):
                continue
            row = dict(rec)
            row["source"] = "o3"
            row["video_uid"] = uid
            row["video_path"] = video
            row["_key"] = stable_key("o3", uid, row.get("tid") or "", row.get("family") or "")
            rows.append(row)
    return rows


def _new_rows(gap: Path, uids: set) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not gap.is_file():
        return rows
    with gap.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = str(rec.get("video_uid") or "")
            fam = str(rec.get("family") or "")
            if uid not in uids or fam not in NEW_FAMS or rec.get("ok") is False:
                continue
            choices = rec.get("choices")
            letter = str(rec.get("letter") or "").strip().upper()[:1]
            video = _valid_video(uid, str(rec.get("video_path") or ""))
            if not isinstance(choices, list) or len(choices) < 4 or letter not in "ABCD":
                continue
            if not video:
                continue
            row = dict(rec)
            row["source"] = "o3"
            row["video_uid"] = uid
            row["video_path"] = video
            row["_key"] = stable_key("o3", uid, row.get("tid") or "", fam)
            rows.append(row)
    return rows


def _one_per_video(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[tuple, Dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("family") or ""), str(row["video_uid"]))
        stem = str(row.get("question") or "").split("\nOptions:")[0]
        prev = best.get(key)
        prev_stem = str(prev.get("question") or "").split("\nOptions:")[0] if prev else ""
        if prev is None or len(stem) > len(prev_stem):
            best[key] = row
    return list(best.values())


def _select_even(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_fam: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in _one_per_video(rows):
        by_fam[str(row.get("family") or "")].append(row)
    sizes = {fam: len(group) for fam, group in by_fam.items() if group}
    reached = [n for n in sizes.values() if n >= LEVEL_MIN]
    level = min(reached) if reached else max(sizes.values(), default=0)
    used: set = set()
    picked: List[Dict[str, Any]] = []
    for fam in sorted(sizes, key=lambda f: (sizes[f], f)):
        group = by_fam[fam]
        target = sizes[fam] if sizes[fam] < LEVEL_MIN else min(level, sizes[fam])
        fresh = sorted((r for r in group if r["video_uid"] not in used), key=lambda r: r.get("_key") or "")
        rest = sorted((r for r in group if r["video_uid"] in used), key=lambda r: r.get("_key") or "")
        chosen = (fresh + rest)[:target]
        picked.extend(chosen)
        used.update(r["video_uid"] for r in chosen)
    return picked


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--graphs", required=True)
    p.add_argument("--gap", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val-list", required=True,
                   help="json with {\"videos\": [{\"video_uid\": ..., \"video_path\": ...}]}")
    p.add_argument("--train-list", default="",
                   help="optional training list; when given, val must be disjoint from it")
    args = p.parse_args()

    val_uids = _uids(Path(args.val_list))
    if not val_uids:
        raise SystemExit(f"empty validation list: {args.val_list}")
    if args.train_list and (val_uids & _uids(Path(args.train_list))):
        raise SystemExit("validation list overlaps the training list")
    graphs = Path(args.graphs)
    if not graphs.is_dir():
        raise SystemExit(f"missing graphs: {graphs}")

    pool = _old_rows(graphs, val_uids) + _new_rows(Path(args.gap), val_uids)
    items = _select_even(pool)
    items = prepare_export_items(items, rebalance=True, shuffle=True, seed=SEED)
    lines = []
    for i, item in enumerate(items):
        row = to_verl_row(item, i, "val", VL8B_THINK_INSTRUCTION)
        row["index"] = i
        lines.append(json.dumps(row, ensure_ascii=False))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    by_fam: Dict[str, int] = defaultdict(int)
    by_fam_letter: Dict[str, int] = defaultdict(int)
    for item in items:
        fam = str(item.get("family") or "")
        by_fam[fam] += 1
        by_fam_letter[f"{fam}:{item.get('letter')}"] += 1
    report = {
        "jsonl": str(out),
        "n": len(items),
        "n_videos": len({r["video_uid"] for r in items}),
        "val_list": str(args.val_list),
        "train_list": str(args.train_list),
        "graphs": str(graphs),
        "gap": str(args.gap),
        "by_family": dict(by_fam),
        "by_family_letter": dict(sorted(by_fam_letter.items())),
        "seed": SEED,
        "letters": "rebalanced within each family",
        "shuffled": True,
        "prompt": VL8B_THINK_INSTRUCTION,
    }
    out.with_name(out.stem + "_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
