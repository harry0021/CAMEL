"""Filter and 0-frame blind-probe gap-bench questions (count_far / between / act_after).

Two passes:
1. Local structural check on the question stem: drop stems that are not valid
   questions or whose gold phrase already echoes the stem.
2. Zero-frame blind probe (3 text-only rollouts: 1 greedy @ temp 0.0 + 2
   stochastic @ temp 0.8, no video frames). A question is dropped if a
   majority (>= 2/3) of blind guesses hit the gold option letter.

    python3 -m selfevo.filter_bench_gap --probe --val /path/to/val_guidance.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .config import DEFAULT_API_BASE, DEFAULT_API_KEY, DEFAULT_MODEL, REPO_ROOT
from .llm import VLMClient
from .probes import batch_text_probe
from .text import answer_echoes_question, as_number, is_question

SRC = REPO_ROOT / "outputs" / "gap-bench" / "questions.jsonl"
KEPT = REPO_ROOT / "outputs" / "gap-bench" / "accepted.jsonl"
DROPPED = REPO_ROOT / "outputs" / "gap-bench" / "dropped.jsonl"


def stem_of(question: str) -> str:
    return str(question or "").split("\nOptions:")[0].strip()


def local_reason(row: Dict[str, Any]) -> str:
    stem = stem_of(row.get("question") or "")
    gold = str(row.get("gold") or "").strip()
    if not is_question(stem):
        return "not_question"
    if as_number(gold) is not None:
        return ""
    if gold and gold.lower() in stem.lower():
        return "answer_in_question"
    if answer_echoes_question(stem, gold):
        return "answer_echoes_question"
    return ""


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter and 0-frame probe gap-bench questions")
    parser.add_argument("--src", default=str(SRC))
    parser.add_argument("--kept", default=str(KEPT))
    parser.add_argument("--dropped", default=str(DROPPED))
    parser.add_argument("--cache", default=str(REPO_ROOT / "outputs" / "gap-bench" / "probe_cache"))
    parser.add_argument("--verl-out", default="", help="also write an aligned-eval jsonl")
    parser.add_argument("--probe", action="store_true", help="3 text-only guesses, no frames")
    parser.add_argument(
        "--val", "--rsi", "--val-guidance", dest="val", default="",
        help="val_guidance.json or result_aligned.jsonl for deficit-guided logging & quota awareness",
    )
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument(
        "--workers",
        type=int,
        default=int(os.environ.get("GAP_PROBE_WORKERS", "250")),
        help="Max concurrent requests to vLLM for 0-frame blind probing (default 250, max 300).",
    )
    args = parser.parse_args()

    if args.val:
        from .rsi_from_val import load_or_compute_guidance
        guidance = load_or_compute_guidance(args.val)
        quotas = {
            k: v for k, v in (guidance.get("target_quotas") or {}).items()
            if k in ("count_far", "between", "act_after")
        }
        print(f"# filter_bench_gap val-guided target quotas: {quotas}", flush=True)

    rows = []
    with Path(args.src).open() as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            row["tid"] = row.get("tid") or f"G{i:05d}"
            rows.append(row)

    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for row in rows:
        reason = local_reason(row)
        if reason:
            row["ok"] = False
            row["reject_reason"] = reason
            dropped.append(row)
        else:
            kept.append(row)
    print(f"local keep {len(kept)} drop {len(dropped)} of {len(rows)}")

    if args.probe and kept:
        workers = max(1, min(int(getattr(args, "workers", 250) or 250), 300))
        client = VLMClient(args.api_base, args.model, args.api_key,
                           max_concurrency=workers)
        by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in kept:
            by_video[str(row.get("video_path") or row.get("video_uid") or "")].append(row)
        probed: List[Dict[str, Any]] = []
        cache = Path(args.cache)

        items: List[Tuple[int, str, List[Dict[str, Any]]]] = [
            (i, video, group) for i, (video, group) in enumerate(by_video.items(), 1)
        ]

        def _probe_one(item: Tuple[int, str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
            i, video, group = item
            uid = str(group[0].get("video_uid") or i)
            return batch_text_probe(group, video, client, cache, uid, "file")

        print(f"probe: {len(items)} videos, workers={workers}", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_probe_one, items):
                probed.extend(res)
                done += 1
                if done % 20 == 0:
                    print(f"probed videos {done}/{len(items)}", flush=True)
        print(f"probed videos {len(items)}/{len(items)}", flush=True)
        kept = [r for r in probed if r.get("ok")]
        dropped.extend(r for r in probed if not r.get("ok"))
        print(f"after probe keep {len(kept)} drop {len(dropped)} by_family={dict(Counter(r.get('family') for r in kept))}")

    kept_path = Path(args.kept)
    dropped_path = Path(args.dropped)
    write_jsonl(kept_path, kept)
    write_jsonl(dropped_path, dropped)
    print(f"wrote {kept_path}")
    print(f"wrote {dropped_path}")
    if args.verl_out:
        instruction = "Answer with only one letter: A, B, C, or D."
        path = Path(args.verl_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            for i, row in enumerate(kept):
                question = str(row.get("question") or "").strip()
                if instruction not in question:
                    question = f"{question}\n\n{instruction}"
                rec = {
                    "index": i,
                    "prompt": [{"role": "user", "content": f"<video>\n{question}"}],
                    "videos": [row.get("video_path") or ""],
                    "reward_model": {"style": "rule", "ground_truth": row.get("letter") or ""},
                    "extra_info": {
                        "family": row.get("family") or "",
                        "source": row.get("source") or "",
                        "video_uid": row.get("video_uid") or "",
                        "gold": row.get("gold") or "",
                        "split": "val",
                    },
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"wrote {path} n={len(kept)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
