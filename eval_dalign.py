from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

SYSTEM = "Answer with the option letter only."
FPS = 2
MAX_FRAMES = 32
MAX_NEW_TOKENS = 16384
PRESENCE_PENALTY = 1.5

DATASETS = {
    "videomme-long":  {"jsonl": "videomme_long.jsonl",              "video_dir": "videomme",       "max_letter": "D"},
    "videoholmes":    {"jsonl": "videoholmes.jsonl",                "video_dir": "videoholmes",    "max_letter": "F"},
    "longvideobench": {"jsonl": "longvideobench.jsonl",             "video_dir": "longvideobench", "max_letter": "E"},
    "mlvu":           {"jsonl": "mlvu.jsonl",                       "video_dir": "mlvu",           "max_letter": "D"},
    "lvbench":        {"jsonl": "lvbench.jsonl",                    "video_dir": "lvbench",        "max_letter": "D"},
}


STRIP_TAIL = {"longvideobench", "mlvu"}
_TAIL_PATTERNS = [
    re.compile(r"\s*Answer with the option'?s letter from the given choices directly\.?\s*$", re.I),
    re.compile(r"\s*Only give the best option\.?\s*$", re.I),
]


def question_of(item: dict, dataset: str) -> str:
    """Return the question text with the <video> placeholder removed."""
    prompt = item.get("prompt")
    if isinstance(prompt, list):
        for segment in prompt:
            if segment.get("role") == "user":
                prompt = segment.get("content")
                break
        else:
            prompt = prompt[0].get("content") if prompt else ""
    text = re.sub(r"<video>", "", str(prompt or "")).strip()
    if dataset in STRIP_TAIL:
        for _ in range(3):
            before = text
            for pattern in _TAIL_PATTERNS:
                text = pattern.sub("", text)
            if text == before:
                break
        text = text.rstrip()
    return text


def video_of(item: dict, root: Path) -> str:
    """Resolve the video path of an item, relative to the video root if needed."""
    video = item.get("videos")
    if isinstance(video, list):
        video = video[0] if video else ""
    video = str(video or "").lstrip("/")
    return video if os.path.isabs(video) else os.path.join(root, video)


def extract_pred(text: str, max_letter: str) -> str:
    hits = re.findall(r"Answer\s*[:：]\s*([A-%s])" % max_letter, text)
    if hits:
        return hits[-1].upper()
    hits = re.findall(r"[\(\[（【]\s*([A-%s])\s*[\)\]）】]" % max_letter, text)
    if hits:
        return hits[0].upper()

    letters = "".join(chr(c) for c in range(ord("A"), ord(max_letter) + 1))
    pattern = re.compile(r"(?<![A-Z])([%s])(?![A-Z])" % letters)
    for line in reversed([ln for ln in text.strip().split("\n") if ln.strip()]):
        found = pattern.findall(line.upper())
        if found:
            return found[-1]
    return ""


def fix_checkpoint(path: Path) -> None:
    tokenizer_config = path / "tokenizer_config.json"
    if tokenizer_config.is_file():
        data = json.loads(tokenizer_config.read_text())
        if isinstance(data.get("extra_special_tokens"), list):
            data.pop("extra_special_tokens")
            tokenizer_config.write_text(json.dumps(data, ensure_ascii=False, indent=2))

    config_path = path / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        text_config = config.get("text_config") or {}
        changed = False
        if not text_config.get("rope_scaling"):
            text_config["rope_scaling"] = {
                "mrope_interleaved": True,
                "mrope_section": [24, 20, 20],
                "rope_type": "default",
            }
            changed = True
        if not text_config.get("rope_theta"):
            text_config["rope_theta"] = 5000000
            changed = True
        if changed:
            config["text_config"] = text_config
            config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))


def patch_video_backend() -> None:
    try:
        import torchcodec.decoders as decoders
    except Exception:
        print("[warn] torchcodec not available; falling back to full video decode, "
              "long videos will be very slow", flush=True)
        return
    if getattr(decoders.VideoDecoder, "_seek_shim", False):
        return
    original_init = decoders.VideoDecoder.__init__

    def init(self, *args, **kwargs):
        kwargs.pop("seek_mode", None)  # not accepted by older torchcodec releases
        return original_init(self, *args, **kwargs)

    decoders.VideoDecoder.__init__ = init
    decoders.VideoDecoder._seek_shim = True


def presence_processor(torch, penalty: float):
    from transformers import LogitsProcessor

    class _PresencePenalty(LogitsProcessor):
        def __call__(self, input_ids, scores):
            seen = torch.zeros_like(scores, dtype=torch.bool)
            seen.scatter_(1, input_ids, True)
            return scores - penalty * seen

    return _PresencePenalty()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--data-dir", default=os.environ.get("DALIGN_DATA_DIR", "./data"),
                        help="directory holding the question files and video folders")
    parser.add_argument("--video-root", default=os.environ.get("DALIGN_VIDEO_ROOT", ""),
                        help="override the video root for this dataset")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="only evaluate the first N items")

    sampling_group = parser.add_mutually_exclusive_group(required=True)
    sampling_group.add_argument("--greedy", action="store_true",
                                help="deterministic decoding (do_sample=False), single pass")
    sampling_group.add_argument("--official", action="store_true",
                                help="official Qwen3-VL sampling parameters "
                                     "(temperature 0.7, top_p 0.8, top_k 20); "
                                     "run several seeds and average")
    parser.add_argument("--seeds", default="1111,2222,3333",
                        help="only used with --official; comma separated")
    args = parser.parse_args()

    if args.greedy:
        seeds = [None]
        sampling = "greedy"
    else:
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        assert seeds, "--official requires at least one seed"
        sampling = "official(seeds=%s)" % ",".join(map(str, seeds))
    print(f"[{args.dataset}] sampling = {sampling}", flush=True)

    spec = DATASETS[args.dataset]
    data_dir = Path(args.data_dir)
    jsonl = data_dir / spec["jsonl"]
    max_letter = spec["max_letter"]
    if not jsonl.is_file():
        raise SystemExit(f"question file not found: {jsonl}")
    video_root = (Path(args.video_root) if args.video_root
                  else data_dir / "videos" / spec["video_dir"])

    model_path = Path(args.model)
    fix_checkpoint(model_path)
    patch_video_backend()

    import torch
    from transformers import AutoProcessor

    with open(model_path / "config.json") as handle:
        model_type = json.load(handle).get("model_type", "")
    if model_type.startswith("qwen3_vl"):
        from transformers import Qwen3VLForConditionalGeneration as Model
    else:
        from transformers import Qwen3_5ForConditionalGeneration as Model

    print(f"[{args.dataset}] loading {model_path} on cuda:{args.gpu}", flush=True)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    video_processor = getattr(processor, "video_processor", None)
    if video_processor is not None:
        video_processor.max_frames = MAX_FRAMES   # default is 768; cap at 32
        video_processor.min_frames = 4
    try:
        model = Model.from_pretrained(model_path, dtype=torch.bfloat16,
                                      device_map=f"cuda:{args.gpu}",
                                      trust_remote_code=True)
    except TypeError:
        model = Model.from_pretrained(model_path, torch_dtype=torch.bfloat16,
                                      device_map=f"cuda:{args.gpu}",
                                      trust_remote_code=True)
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    items = [json.loads(line) for line in jsonl.open()]
    if args.limit:
        items = items[: args.limit]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    penalty = presence_processor(torch, PRESENCE_PENALTY)

    def run_one_seed(seed):
        """Evaluate every item once. Returns (n, correct, errors, no_pred, secs)."""
        tag = "greedy" if seed is None else f"seed{seed}"
        cache = out_dir / f"predictions_{tag}.jsonl"
        done = set()
        if cache.is_file():  # resume
            for line in cache.open():
                try:
                    done.add(json.loads(line)["index"])
                except Exception:
                    pass
        start, correct = time.time(), 0.0
        with cache.open("a") as handle:
            for position, item in enumerate(items, 1):
                index = int(item.get("index", position - 1))
                if index in done:
                    continue
                gold = str(item.get("reward_model", {}).get("ground_truth", "")).strip().upper()[:1]
                video = video_of(item, video_root)
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": [
                        {"type": "video", "video": video,
                         "fps": FPS, "max_frames": MAX_FRAMES},
                        {"type": "text", "text": question_of(item, args.dataset)},
                    ]},
                ]
                item_start = time.time()
                error, response = "", ""
                try:
                    inputs = processor.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True,
                        return_dict=True, return_tensors="pt")
                    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v)
                              for k, v in inputs.items()}
                    if seed is None:
                        generate_args = {"max_new_tokens": MAX_NEW_TOKENS,
                                         "do_sample": False}
                    else:
                        torch.manual_seed(seed + index)
                        torch.cuda.manual_seed_all(seed + index)
                        generate_args = {"max_new_tokens": MAX_NEW_TOKENS,
                                         "do_sample": True,
                                         "temperature": 0.7, "top_p": 0.8, "top_k": 20}
                    generate_args["logits_processor"] = [penalty]
                    with torch.inference_mode():
                        output = model.generate(**inputs, **generate_args)
                    generated = output[0][inputs["input_ids"].shape[-1]:]
                    response = processor.decode(generated, skip_special_tokens=True).strip()
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"[:300]

                pred = "" if error or not response.strip() else extract_pred(response, max_letter)
                record = {"index": index, "gold": gold, "pred": pred,
                          "score": float(bool(pred) and pred == gold),
                          "response": response, "error": error, "video": video,
                          "secs": round(time.time() - item_start, 1), "seed": seed}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                correct += record["score"]
                if position % 10 == 0 or position == len(items):
                    elapsed = time.time() - start
                    eta = elapsed / position * (len(items) - position) / 60
                    print(f"  [{tag}] {position}/{len(items)}  "
                          f"acc={correct / position * 100:.2f}%  eta={eta:.1f}min", flush=True)

        rows = [json.loads(line) for line in cache.open()]
        return (len(rows),
                sum(r["score"] for r in rows),
                sum(1 for r in rows if r["error"]),
                sum(1 for r in rows if not r["pred"]),
                time.time() - start)

    per_seed = {}
    overall_start = time.time()
    for seed in seeds:
        tag = "greedy" if seed is None else f"seed{seed}"
        n, correct, errors, no_pred, secs = run_one_seed(seed)
        accuracy = correct / n if n else 0.0
        per_seed[tag] = {"n": n, "correct": correct, "accuracy": accuracy,
                         "request_errors": errors, "no_pred": no_pred,
                         "minutes": round(secs / 60, 1)}
        print(f"[{tag}] n={n} acc={accuracy * 100:.4f}%", flush=True)

    accuracies = [entry["accuracy"] for entry in per_seed.values()]
    result = {
        "dataset": args.dataset,
        "sampling": sampling,
        "accuracy": sum(accuracies) / len(accuracies),   # mean over seeds
        "accuracy_per_seed": {tag: entry["accuracy"] for tag, entry in per_seed.items()},
        "detail": per_seed,
        "system_prompt": SYSTEM, "prompt_format": "unified_system_message",
        "parse": "letter_extraction",
        "presence_penalty": PRESENCE_PENALTY,
        "fps": FPS, "max_frames": MAX_FRAMES, "max_tokens": MAX_NEW_TOKENS,
        "model": str(model_path), "video_root": str(video_root),
        "minutes": round((time.time() - overall_start) / 60, 1),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
