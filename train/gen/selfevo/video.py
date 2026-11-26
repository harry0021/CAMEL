from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import DEFAULT_VIDEO_ROOT, MAX_SIDE


def _ffprobe_bin() -> str:
    """Resolve ffprobe binary from environment or system PATH."""
    for cand in (
        os.environ.get("SELFEVO_FFPROBE"),
        shutil.which("ffprobe"),
        "ffprobe",
    ):
        if not cand:
            continue
        if os.path.isabs(cand):
            if os.path.isfile(cand):
                return cand
        elif shutil.which(cand):
            return cand
    return "ffprobe"


_FFPROBE_TIMEOUT = float(os.environ.get("SELFEVO_FFPROBE_TIMEOUT", "60"))
_DURATION_CACHE: Dict[str, float] = {}


def ffprobe_duration(path: str) -> float:
    """Return video duration in seconds via ffprobe."""
    path = str(path)
    if path in _DURATION_CACHE:
        return _DURATION_CACHE[path]
    dur = 0.0
    try:
        r = subprocess.run(
            [_ffprobe_bin(), "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=_FFPROBE_TIMEOUT,
        )
        dur = float((r.stdout or "").strip() or 0.0)
    except Exception as exc:
        print(f"[warn] ffprobe failed ({type(exc).__name__}), duration=0: {path}",
              file=sys.stderr, flush=True)
        dur = 0.0
    if dur <= 0.0:
        print(f"[warn] ffprobe returned duration 0 for: {path}",
              file=sys.stderr, flush=True)
    _DURATION_CACHE[path] = dur
    return dur


def uniform_timestamps(start: float, end: float, n: int) -> List[float]:
    if n <= 1:
        return [round((start + end) / 2.0, 3)]
    if end <= start:
        return [round(start, 3)]
    step = (end - start) / (n - 1)
    return [round(start + i * step, 3) for i in range(n)]


def _extract_jpeg_bytes(video_path: str, ts: float, max_side: int) -> bytes:
    vf = (
        f"scale='if(gt(iw,ih),{max_side},-2)':'if(gt(iw,ih),-2,{max_side})'"
        f",format=yuvj420p"
    )
    for delta in (0.0, 0.2, -0.2, 0.5, -0.5, 1.0, -1.0):
        t = max(0.0, ts + delta)
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-ss", f"{t:.3f}", "-i", video_path, "-vf", vf,
            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg",
            "-strict", "unofficial", "-q:v", "2", "pipe:1",
        ]
        try:
            img = subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=20)
            if img:
                return img
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            continue
    raise RuntimeError(f"frame extraction failed: {video_path} @ {ts:.3f}s")


def cached_frame_path(
    cache_dir: Path,
    video_uid: str,
    ts: float,
    max_side: int,
) -> Path:
    return cache_dir / f"{video_uid}_{ts:.3f}_s{max_side}.jpg"


def ensure_frame(
    video_path: str,
    ts: float,
    cache_dir: Path,
    video_uid: str,
    max_side: int = MAX_SIDE,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cached_frame_path(cache_dir, video_uid, ts, max_side)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    raw = _extract_jpeg_bytes(video_path, ts, max_side)
    tmp = dest.with_suffix(".tmp.jpg")
    tmp.write_bytes(raw)
    tmp.replace(dest)
    return dest


def _image_part(path: Path, image_mode: str) -> Dict[str, object]:
    if image_mode == "file":
        url = "file://" + os.path.abspath(str(path))
    else:
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        url = f"data:image/jpeg;base64,{b64}"
    return {"type": "image_url", "image_url": {"url": url}}


def build_frame_parts(
    video_path: str,
    timestamps: List[float],
    cache_dir: Path,
    video_uid: str,
    image_mode: str = "file",
    intro: str = "",
    labels: Optional[List[str]] = None,
    max_side: int = MAX_SIDE,
    max_images: int = 48,
) -> Tuple[List[Dict[str, object]], List[float]]:
    parts: List[Dict[str, object]] = []
    if intro:
        parts.append({"type": "text", "text": intro})
    ok: List[float] = []
    labels = labels or []
    for i, t in enumerate(timestamps[:max_images]):
        try:
            path = ensure_frame(video_path, t, cache_dir, video_uid, max_side)
        except Exception:
            continue
        tag = labels[i] if i < len(labels) and labels[i] else f"[t={t:.1f}s]:"
        parts.append({"type": "text", "text": tag})
        parts.append(_image_part(path, image_mode))
        ok.append(t)
    return parts, ok


def atomic_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_video_path(uid: str, video_root: str = "", video_path: str = "") -> str:
    root = video_root or os.environ.get("SELFEVO_VIDEO_ROOT", "") or DEFAULT_VIDEO_ROOT
    if video_path:
        if os.path.isabs(video_path) and os.path.isfile(video_path):
            return video_path
        if root:
            cand = os.path.join(root, video_path.lstrip("/"))
            if os.path.isfile(cand):
                return os.path.abspath(cand)
        if os.path.isfile(video_path):
            return os.path.abspath(video_path)
        return os.path.join(root, video_path.lstrip("/")) if root else video_path
    if root:
        for ext in (".mp4", ".mkv", ".webm", ".avi"):
            cand = os.path.join(root, f"{uid}{ext}")
            if os.path.isfile(cand):
                return os.path.abspath(cand)
    return ""
