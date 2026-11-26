"""Two-part MCQ verification reward for VERL GRPO training (Qwen3-VL).

Usage in VERL trainer config:
    reward.custom_reward_function.path=/path/to/reward_mcq.py
    reward.custom_reward_function.name=compute_score_analyze_answer

This is the reward referenced by the Method section. The training prompt
requires exactly this format:

    Analyze: <a brief analysis of the video>
    Answer: X

`ground_truth` is the reference option letter (A-D). The reward is binary:
1.0 only when an `Analyze:` section (either spelling, `Analyze`/`Analyse`)
appears before an `Answer:` line and the letter extracted from that last
`Answer:` line matches the reference letter. Missing either part, the two
parts in the wrong order, or a wrong letter all score 0.0; there is no
fallback to a bare letter elsewhere in the output.
"""

from __future__ import annotations

import re
from typing import Any

# Both spellings are accepted; these only detect whether the marker is present.
_ANALYZE_MARK = re.compile(r"^\s*analy(?:s|z)e\s*[:：]", re.I)
_ANSWER_MARK = re.compile(r"^\s*answer\s*[:：]", re.I)


def _letter_in_analyze_answer(text: Any, letters: str = "ABCD") -> str:
    """Return the letter from the last `Answer:` line, or "" if the required
    format is absent.

    The format is present only when an `Analyze:` marker appears before that
    `Answer:` line. Wrapped forms such as `(A)`, `A.`, or `A)` on the
    `Answer:` line are accepted.
    """
    raw = str(text or "")
    lines = raw.splitlines()

    ai = -1
    for i, ln in enumerate(lines):
        if _ANALYZE_MARK.match(ln):
            ai = i
            break
    aj = -1
    for i, ln in enumerate(lines):
        if _ANSWER_MARK.match(ln):
            aj = i

    # Missing Analyze section / missing Answer line / wrong order -> invalid.
    if ai < 0 or aj < 0 or ai >= aj:
        return ""

    target = re.sub(r"^\s*answer\s*[:：]", "", lines[aj], flags=re.I)
    rx = re.compile(rf"(?<![A-Z])([{letters}])(?![A-Z])")
    found = rx.findall(target.upper())
    return found[-1] if found else ""


def compute_score_analyze_answer(
    data_source: str = "",
    solution_str: str = "",
    ground_truth: str = "",
    extra_info: Any = None,
    **kwargs: Any,
) -> dict:
    """Score 1.0 only for `Analyze: ...` followed by `Answer: X` with X correct."""
    gold = str(ground_truth or "").strip().upper()[:1]
    if gold not in "ABCD":
        gold = ""
    pred = _letter_in_analyze_answer(solution_str)
    ok = bool(gold) and gold == pred
    return {"score": 1.0 if ok else 0.0, "acc": 1.0 if ok else 0.0, "pred": pred}
