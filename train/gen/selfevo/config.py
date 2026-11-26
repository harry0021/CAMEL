from __future__ import annotations

import os
from pathlib import Path

PIPELINE_VERSION = "selfevo-1.37-guided"
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

DEFAULT_MODEL = os.environ.get("SELFEVO_MODEL", "Qwen3-VL-8B-Instruct")
DEFAULT_API_BASE = os.environ.get(
    "SELFEVO_API_BASE",
    os.environ.get("OPENAI_API_BASE", "http://127.0.0.1:8000/v1"),
)
DEFAULT_API_KEY = os.environ.get(
    "SELFEVO_API_KEY", os.environ.get("OPENAI_API_KEY", "EMPTY"),
)
DEFAULT_VIDEO_ROOT = os.environ.get(
    "SELFEVO_VIDEO_ROOT",
    os.environ.get("VIDEO_ROOT", str(REPO_ROOT / "data" / "datasets")),
)
DEFAULT_CG_VIDEO_ROOT = os.environ.get(
    "CG_VIDEO_ROOT", str(Path(DEFAULT_VIDEO_ROOT) / "CG-Bench" / "videos")
)
DEFAULT_VMME_VIDEO_ROOT = os.environ.get(
    "VMME_VIDEO_ROOT", str(Path(DEFAULT_VIDEO_ROOT) / "Video-MME" / "videos")
)
DEFAULT_OUTPUT_ROOT = str(REPO_ROOT / "outputs")

MAX_SIDE = 432
CHRONICLE_MAX_SIDE = 346  # 0.8 * 432; dense chronicle only
DEFAULT_IMAGE_MODE = "file"

# Observation: dense whole-video chronicle (coarse), then dense look per event.
CHRONICLE_MAX_FRAMES = 128
CHRONICLE_MIN_INTERVAL = 2.0
MAX_CHRONICLE_EVENTS = 16
CHRONICLE_MAX_TOKENS = 8192
OBSERVE_MAX_TOKENS = 1536
FINE_MAX_FRAMES = 12
FINE_MIN_INTERVAL = 2.0
# Fine looks must see this span's chronicle census including P-ids.
FINE_CONTRACT = "clip-census-pid"
# Chronicle assigns global person ids. Events are scene-length, not 20s shots.
CHRONICLE_CONTRACT = "persist-pid-exact-scene"
STORYLINE_FRAMES = 48
MAX_STORYLINE_BEATS = 16
MIN_BEAT_SEC = 4.0
MAX_BEAT_SEC = 24.0
BEAT_MERGE_OVERLAP = 0.65
DRAFT_SEC = 16.0
DRAFT_OVERLAP = 4.0
DRAFT_FRAMES = 8
MAX_DRAFT_WINDOWS = 16
MIN_CARD_CONFIDENCE = 0.55
MIN_ACTION_SPAN = 4.0
MAX_FACTS_PER_CARD = 3
MAX_ENTITIES_PER_CARD = 8
MAX_RELATIONS_PER_CARD = 4
MAX_SCENE_WORDS = 5
ANSWER_COMPETE_JACCARD = 0.3
LOCK_FACT_OVERLAP = 0.45

# Default per-video motif sampling budgets across the 11 families
# (overridden dynamically by val-guided deficit routing via --rsi / --val-guidance).
MAX_LOCAL_TASKS = 8       # detail
MAX_WITH_TASKS = 4        # with
MAX_RELATION_TASKS = 4    # relation
MAX_COUNT_TASKS = 2       # count
MAX_COUNT_FAR_TASKS = 2   # count_far
MAX_FIRST_TASKS = 4       # first
MAX_LATER_TASKS = 4       # later
MAX_CHANGE_TASKS = 2      # change
MAX_ACT_AFTER_TASKS = 2   # act_after
MAX_ORDER_TASKS = 4       # order
MAX_BETWEEN_TASKS = 2     # between

MAX_CAUSE_TASKS = 2
MAX_CAUSE_CHECKS = 8
MAX_GIST_TASKS = 1
MAX_GIST_EVENTS = 6
MAX_SPLIT_TASKS = 4
MAX_SPLIT_LINKS = 8
MAX_IDENTITY_LINKS = 8
MAX_TARGETED = 6
MIN_ORDER_EVENTS = 3
MAX_ORDER_EVENTS = 4
MIN_COUNT_EVENTS = 2
EVENT_OVERLAP_MAX = 0.40
ENABLE_REASON = False
MIN_ROLE_WORDS = 2
MAX_ROLE_WORDS = 7
MIN_LOCK_WORDS = 4
MAX_LOCK_WORDS = 18
MAX_ANSWER_WORDS = 6

CLUE_FRAMES_PER_SPAN = 12
DENSE_ANSWER_FRAMES = 48
DENSE_ANSWER_ROLLOUTS = 2
PROBE_ROLLOUTS = 2
# Forced-guess text-only rollouts. Reject only if a majority of rollouts
# land on the gold letter. One lucky sample is not a shortcut.
TEXT_PROBE_ROLLOUTS = 3
MIN_LINK_CONFIDENCE = 0.70
COMPETE_MIN = 2

GENERIC_ANSWERS = {
    "person", "someone", "somebody", "something", "the object", "object",
    "item", "things", "thing", "stuff", "unknown", "unclear", "nothing",
    "the person", "a person", "none", "n/a", "na", "no", "empty",
    "not visible", "none visible", "n.a.", "-",
}
