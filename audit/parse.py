"""Turn a model's text answer into one value per question.

Single-question trials: the last standalone 1-7 (ratings) or the first
standalone A-D (comprehension; "A" can also be an article later in prose).
Multi-question trials: lines numbered "1." "2."; falls back to the n-th
token of the right type if the model drops the numbering.
Anything unparseable becomes None (counted, never guessed).
"""
from __future__ import annotations

import re
from typing import List, Optional

# A digit 1-7 not part of a longer number or a decimal ("6.5", "10", "1/10").
_LIKERT = re.compile(r"(?<![\d.])([1-7])(?!\d|\.\d|/\d{2})")
_MC = re.compile(r"\b([ABCD])\b")


def _first(pat, s: str) -> Optional[str]:
    m = pat.search(s)
    return m.group(1) if m else None


def parse(text: str, questions: List[dict]) -> List[Optional[str]]:
    text = (text or "").strip()
    pats = {"likert7": _LIKERT, "mc4": _MC}
    if len(questions) == 1:
        q = questions[0]
        if q["answer_type"] == "likert7":
            # Last, not first: a model that restates the scale ("from 1 to 7,
            # I'd say 5") puts its answer after the echo.
            vals = _LIKERT.findall(text)
            return [vals[-1] if vals else None]
        return [_first(pats[q["answer_type"]], text)]

    out: List[Optional[str]] = []
    numbered = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)[.):]\s*(.*)", line)
        if m:
            numbered[int(m.group(1))] = m.group(2)
    if len(numbered) >= len(questions):
        for i, q in enumerate(questions, 1):
            out.append(_first(pats[q["answer_type"]], numbered.get(i, "")))
        return out
    # Fallback: take values of each type in order of appearance.
    seen = {k: [m.group(1) for m in p.finditer(text)] for k, p in pats.items()}
    used = {k: 0 for k in pats}
    for q in questions:
        k = q["answer_type"]
        vals = seen[k]
        out.append(vals[used[k]] if used[k] < len(vals) else None)
        used[k] += 1
    return out
