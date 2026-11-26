#!/usr/bin/env python3
"""Aligned evaluation on the frozen diagnostic validation set D_val (11 motif families).

Evaluates the current policy on D_val via an OpenAI-compatible vLLM endpoint and
records empirical accuracy per motif family (extra_info.family) in
result_aligned.jsonl for deficit-guided task acquisition.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

from openai import OpenAI

from selfevo.config import DEFAULT_VIDEO_ROOT, REPO_ROOT
from selfevo.video import resolve_video_path

DEFAULT_JSONL = str(REPO_ROOT / "data" / "selfevo_val.jsonl")
DEFAULT_SAMPLE_FPS = 2
DEFAULT_MAX_FRAMES = 32
SAVE_BATCH = 20
OFFICIAL_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 1.5,
}
OFFICIAL_SEED = 1234

_VIDEO_TAG = re.compile(r"<video>")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}", re.S)
_ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
_THINK_OPEN = re.compile(r"<think(?:ing)?\s*>", re.I | re.S)
_THINK_CLOSE = re.compile(r"</think(?:ing)?\s*>", re.I | re.S)


class EvalProgress:
    """In-place progress bar on a TTY; one line per save-batch when piped."""

    def __init__(
        self,
        total: int,
        label: str = "",
        already: int = 0,
        overall: int = 0,
        cached_correct: int = 0,
    ) -> None:
        self.total = max(int(total), 0)
        self.label = label
        self.already = int(already)
        self.overall = int(overall) or (self.already + self.total)
        self.cached_correct = int(cached_correct)
        self.done = 0
        self.correct = 0
        self.errors = 0
        self.t0 = time.time()
        self._tty = sys.stderr.isatty()
        self._last_len = 0

    def update(self, rec: Dict[str, Any], force_line: bool = False) -> None:
        self.done += 1
        if float(rec.get("score") or 0) > 0:
            self.correct += 1
        if rec.get("error"):
            self.errors += 1
        if self._tty or force_line or self.done == self.total:
            self._draw(newline=not self._tty or self.done == self.total)

    def close(self) -> None:
        if self._tty and self.done and self.done != self.total:
            self._draw(newline=True)

    def _draw(self, newline: bool = False) -> None:
        elapsed = max(time.time() - self.t0, 1e-6)
        pct = (self.done / self.total) if self.total else 1.0
        width = 28
        filled = int(width * pct) if self.total else width
        bar = "#" * filled + "-" * (width - filled)
        acc = (self.correct / self.done) if self.done else 0.0
        all_n = self.already + self.done
        all_ok = self.cached_correct + self.correct
        all_acc = (all_ok / all_n) if all_n else 0.0
        remain = max(self.total - self.done, 0)
        eta = (remain * elapsed / self.done) if self.done else 0.0
        label = f"[{self.label}] " if self.label else ""
        line = (
            f"{label}[{bar}] {self.done}/{self.total} {100 * pct:5.1f}%  "
            f"acc={100 * acc:5.1f}%  all={all_n}/{self.overall} "
            f"({100 * all_acc:5.1f}%)  {elapsed / 60:.1f}min  "
            f"eta={eta / 60:.1f}min  err={self.errors}"
        )
        if self._tty and not newline:
            pad = max(self._last_len - len(line), 0)
            sys.stderr.write("\r" + line + (" " * pad))
            sys.stderr.flush()
            self._last_len = len(line)
            return
        if self._tty:
            pad = max(self._last_len - len(line), 0)
            sys.stderr.write("\r" + line + (" " * pad) + "\n")
            sys.stderr.flush()
            self._last_len = 0
            return
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def make_extractor(max_letter: str = "D"):
    max_letter = (max_letter or "D").upper()
    if not ("A" <= max_letter <= "H"):
        max_letter = "D"
    letters = "".join(chr(c) for c in range(ord("A"), ord(max_letter) + 1))
    rx = re.compile(rf"(?<![A-Z])([{letters}])(?![A-Z])")

    def extract(text: Any) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""
        if _THINK_CLOSE.search(raw):
            tail = raw[list(_THINK_CLOSE.finditer(raw))[-1].end():]
            chunks = [m.group(1) for m in _BOXED.finditer(tail)] + [
                m.group(1) for m in _ANSWER_TAG.finditer(tail)
            ]
            if chunks:
                hit = rx.search(chunks[-1].strip().upper())
                return hit.group(1) if hit else ""
            hit = rx.search(tail.upper())
            return hit.group(1) if hit else ""
        if _THINK_OPEN.search(raw):
            return ""
        chunks = [m.group(1) for m in _BOXED.finditer(raw)] + [
            m.group(1) for m in _ANSWER_TAG.finditer(raw)
        ]
        if chunks:
            hit = rx.search(chunks[-1].strip().upper())
            return hit.group(1) if hit else ""
        found = rx.findall(raw.upper())
        return found[-1] if found else ""

    return extract


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r") as f:
        for lineno, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item.get("index"), int):
                item["index"] = lineno
            items.append(item)
    return items


def load_cache(path: str) -> Dict[int, Dict[str, Any]]:
    records: Dict[int, Dict[str, Any]] = {}
    if not os.path.exists(path):
        return records
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            idx = data.get("index")
            if idx is not None and idx not in records:
                records[idx] = data
    return records


def served_model_root(api_base: str, api_key: str) -> str:
    try:
        req = urllib.request.Request(
            api_base.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode())
        return data["data"][0].get("root", "")
    except Exception as exc:
        return f"<unknown: {type(exc).__name__}: {exc}>"


def query_one(
    client: OpenAI,
    model: str,
    video_path: str,
    query: str,
    num_frames: int,
    max_tokens: int,
    no_think: bool = False,
    fps: int = DEFAULT_SAMPLE_FPS,
    sampling: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> str:
    content: List[Dict[str, Any]] = [
        {"type": "video_url", "video_url": {"url": f"file://{os.path.abspath(video_path)}"}},
        {"type": "text", "text": query},
    ]
    body: Dict[str, Any] = {
        "media_io_kwargs": {
            "video": {"fps": fps, "max_frames": num_frames},
        },
        "mm_processor_kwargs": {
            "do_sample_frames": False,
        },
    }
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}

    temperature = 0.0
    top_p = 1.0
    extra_kw: Dict[str, Any] = {}
    if sampling:
        temperature = float(sampling.get("temperature", 0.0))
        top_p = float(sampling.get("top_p", 1.0))
        if sampling.get("presence_penalty", 0.0):
            extra_kw["presence_penalty"] = float(sampling["presence_penalty"])
        if sampling.get("top_k", 0):
            body["top_k"] = int(sampling["top_k"])
    if seed is not None:
        extra_kw["seed"] = int(seed)

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        extra_body=body,
        **extra_kw,
    )
    return resp.choices[0].message.content or ""


def score_record(rec: Dict[str, Any], extract, gt_raw: str) -> Dict[str, Any]:
    gold = extract(gt_raw) or str(gt_raw or "").strip().upper()[:1]
    pred = extract(rec.get("response", ""))
    out = dict(rec)
    out["gold"] = gold
    out["pred"] = pred
    out["gold_raw"] = gt_raw
    out["score"] = 1.0 if (gold and gold == pred) else 0.0
    return out


def _star_worker(job) -> Dict[str, Any]:
    (
        index, item, video_root, model, num_frames, max_tokens,
        api_base, api_key, max_letter, no_think, fps, sampling, seed,
    ) = job
    extract = make_extractor(max_letter)
    gt_raw = item.get("reward_model", {}).get("ground_truth", "")
    extra = item.get("extra_info") or {}

    if item.get("error"):
        rec = score_record(
            {"index": index, "response": "", "error": item["error"], "secs": 0},
            extract, gt_raw,
        )
    else:
        client = OpenAI(base_url=api_base, api_key=api_key, timeout=900, max_retries=3)
        video_file = item["videos"][0]
        video_path = (
            video_file if os.path.isabs(video_file) and os.path.isfile(video_file)
            else resolve_video_path("", video_root, video_file)
        )
        raw_prompt = ""
        for turn in item.get("prompt", []):
            if turn.get("role") == "user":
                raw_prompt = str(turn.get("content", ""))
                break
        query = _VIDEO_TAG.sub("", str(raw_prompt or "")).strip()

        t0 = time.time()
        try:
            resp = query_one(
                client, model, video_path, query, num_frames, max_tokens,
                no_think, fps, sampling=sampling, seed=seed,
            )
            raw_rec = {"index": index, "response": resp, "error": "", "secs": round(time.time() - t0, 1)}
        except Exception as exc:
            raw_rec = {
                "index": index,
                "response": "",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "secs": round(time.time() - t0, 1),
            }
        rec = score_record(raw_rec, extract, gt_raw)

    rec["family"] = extra.get("family") or ""
    rec["source"] = extra.get("source") or ""
    rec["video_uid"] = extra.get("video_uid") or ""
    rec["tid"] = extra.get("tid") or ""
    return rec


def family_scores(items: List[Dict[str, Any]], records: Dict[int, Dict[str, Any]]) -> Dict[str, Any]:
    buckets: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    by_src: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    for item in items:
        rec = records.get(item["index"]) or {}
        if not rec:
            continue
        extra = item.get("extra_info") or {}
        fam = str(extra.get("family") or rec.get("family") or "")
        src = str(extra.get("source") or rec.get("source") or "")
        hit = int(rec.get("score") or 0)
        if fam:
            buckets[fam]["n"] += 1
            buckets[fam]["correct"] += hit
        if src:
            by_src[src]["n"] += 1
            by_src[src]["correct"] += hit

    def _acc(st: Dict[str, int]) -> Dict[str, Any]:
        n = st["n"]
        return {"n": n, "correct": st["correct"], "accuracy": round(st["correct"] / n, 4) if n else 0.0}

    return {
        "by_family": {k: _acc(v) for k, v in sorted(buckets.items())},
        "by_source": {k: _acc(v) for k, v in sorted(by_src.items())},
    }


def _flush_batch(fh, rows: List[Dict[str, Any]]) -> None:
    for rec in rows:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    fh.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="Val-set aligned capability diagnosis")
    parser.add_argument("--dataset", default="selfevo_val")
    parser.add_argument("--jsonl", default=os.environ.get("SELFEVO_VAL_JSONL", DEFAULT_JSONL))
    parser.add_argument("--model", default=os.environ.get("VERIFY_MODEL", "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--video-root", type=str, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--fps", type=int, default=DEFAULT_SAMPLE_FPS)
    parser.add_argument("--num-processes", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-letter", default="D")
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument(
        "--official",
        action="store_true",
        help="Use Qwen3-VL-8B official sampling (temperature=0.7 top_p=0.8 top_k=20 presence_penalty=1.5 seed=1234); default is greedy.",
    )
    parser.add_argument("--expect-root", default="")
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_API_BASE", "http://localhost:8000/v1"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "no"))
    args = parser.parse_args()

    jsonl = args.jsonl
    if not os.path.isfile(jsonl):
        raise SystemExit(
            f"missing {jsonl}\n"
            "Run bash run_build_val.sh first to generate the validation set."
        )
    items = load_jsonl(jsonl)
    if args.sample:
        items = items[: args.sample]
    max_letter = args.max_letter.upper()
    num_frames = args.num_frames
    fps = args.fps
    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = os.path.join(args.output_dir, "cache_aligned.jsonl")
    result_path = os.path.join(args.output_dir, "result_aligned.jsonl")

    sampling = dict(OFFICIAL_SAMPLING) if args.official else None
    seed = OFFICIAL_SEED if args.official else None

    if args.rescore:
        cache = load_cache(cache_path)
        if not cache:
            raise SystemExit(f"no cache: {cache_path}")
        gt_by_idx = {
            it["index"]: it.get("reward_model", {}).get("ground_truth", "") for it in items
        }
        extract = make_extractor(max_letter)
        extra_by_idx = {it["index"]: (it.get("extra_info") or {}) for it in items}
        updated = []
        for idx, rec in cache.items():
            row = score_record(rec, extract, gt_by_idx.get(idx, rec.get("gold_raw", "")))
            extra = extra_by_idx.get(idx) or {}
            row["family"] = rec.get("family") or extra.get("family") or ""
            row["source"] = rec.get("source") or extra.get("source") or ""
            row["video_uid"] = rec.get("video_uid") or extra.get("video_uid") or ""
            row["tid"] = rec.get("tid") or extra.get("tid") or ""
            updated.append(row)
        with open(cache_path, "w") as fh:
            for r in sorted(updated, key=lambda x: x["index"]):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        cache = {r["index"]: r for r in updated}
    else:
        root = served_model_root(args.api_base, args.api_key)
        if args.expect_root and args.expect_root not in root:
            raise SystemExit(f"expect-root {args.expect_root!r} not in {root!r}")
        cache = load_cache(cache_path)
        todo = [it for it in items if it["index"] not in cache]
        if todo:
            ctx = mp.get_context("spawn")
            jobs = [
                (
                    it["index"], it, args.video_root, args.model, num_frames,
                    args.max_tokens, args.api_base, args.api_key, max_letter,
                    args.no_think, fps, sampling, seed,
                )
                for it in todo
            ]
            done = 0
            pending: List[Dict[str, Any]] = []
            cached_correct = sum(1 for r in cache.values() if float(r.get("score") or 0) > 0)
            bar = EvalProgress(
                len(jobs),
                label=args.dataset,
                already=len(cache),
                overall=len(items),
                cached_correct=cached_correct,
            )
            with ctx.Pool(processes=args.num_processes) as pool, open(cache_path, "a") as fh:
                for rec in pool.imap_unordered(_star_worker, jobs, chunksize=1):
                    pending.append(rec)
                    cache[rec["index"]] = rec
                    done += 1
                    flush = len(pending) >= SAVE_BATCH or done == len(jobs)
                    if flush:
                        _flush_batch(fh, pending)
                        pending = []
                    bar.update(rec, force_line=flush)
            bar.close()

    all_records = {it["index"]: cache.get(it["index"], {}) for it in items}
    got = [r for r in all_records.values() if r]
    correct = sum(1 for r in got if r.get("score", 0) > 0)
    gold_counter = Counter((r.get("gold") or "").upper() for r in got)
    majority_letter, majority_n = gold_counter.most_common(1)[0] if gold_counter else ("", 0)

    summary: Dict[str, Any] = {
        "dataset": args.dataset,
        "model": args.model,
        "num_frames": num_frames,
        "fps": fps,
        "instruction": "embedded",
        "max_letter": max_letter,
        "total": len(items),
        "evaluated": len(got),
        "correct": correct,
        "accuracy": round(correct / len(got), 4) if got else 0.0,
        "majority_letter": majority_letter,
        "majority_baseline": round(majority_n / len(got), 4) if got else 0.0,
        "always_D_baseline": round(gold_counter.get("D", 0) / len(got), 4) if got else 0.0,
        "errors": sum(1 for r in got if r.get("error")),
        "empty_response": sum(1 for r in got if not r.get("response")),
        "no_pred_extracted": sum(1 for r in got if not r.get("pred")),
        "avg_secs": round(sum(r.get("secs", 0) for r in got) / len(got), 1) if got else 0,
        "sampling": (
            dict(OFFICIAL_SAMPLING, seed=OFFICIAL_SEED)
            if args.official
            else {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "presence_penalty": 0.0, "seed": None}
        ),
    }
    summary.update(family_scores(items, all_records))
    with open(result_path, "w") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("\n==== SUMMARY ====")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
