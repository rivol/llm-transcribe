"""Output quality checks: repetition loops and giant lines.

Thresholds were calibrated on real meeting transcripts: normal argon runs have lines of up to ~110
words, no run of 3 identical consecutive lines from one speaker, and no 4-word sequence
repeated more than twice within a line.
"""

import re
from collections import Counter
from difflib import SequenceMatcher
from typing import List, Optional

from . import defaults
from .models import TranscriptionLine
from .timestamp_utils import format_timestamp


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def _near_same(a: str, b: str) -> bool:
    if a == b:
        return True
    return len(a.split()) >= 5 and SequenceMatcher(None, a, b).ratio() >= 0.9


def find_repetition(lines: List[TranscriptionLine]) -> Optional[str]:
    """Describe the first repetition loop, or None.

    - a run of >= REPEAT_RUN_LINES consecutive (near-)identical lines from one speaker
      (>= REPEAT_RUN_SHORT_LINES for lines under 3 words, since "Yeah." twice is normal);
    - a 4-word sequence repeated >= REPEAT_NGRAM_COUNT times within one line.
    """
    run = 1
    for i in range(1, len(lines) + 1):
        if i < len(lines):
            a, b = _norm(lines[i - 1].text), _norm(lines[i].text)
            if a and lines[i].speaker == lines[i - 1].speaker and _near_same(a, b):
                run += 1
                continue
        if run > 1:
            words = len(_norm(lines[i - 1].text).split())
            needed = defaults.REPEAT_RUN_LINES if words >= 3 else defaults.REPEAT_RUN_SHORT_LINES
            if run >= needed:
                first = lines[i - run]
                return f"{run} repeated lines from {format_timestamp(first.timestamp).strip('[]')}"
        run = 1
    for line in lines:
        words = _norm(line.text).split()
        if len(words) < 8:
            continue
        gram, count = Counter(tuple(words[j:j + 4]) for j in range(len(words) - 3)).most_common(1)[0]
        if count >= defaults.REPEAT_NGRAM_COUNT:
            return f"'{' '.join(gram)}' x{count} in line at {format_timestamp(line.timestamp).strip('[]')}"
    return None


def find_long_lines(lines: List[TranscriptionLine]) -> List[str]:
    """Lines with more than LONG_LINE_WORDS words (the model ignored the ~15 s per line rule)."""
    return [
        f"{format_timestamp(line.timestamp).strip('[]')} ({len(line.text.split())} words)"
        for line in lines
        if len(line.text.split()) > defaults.LONG_LINE_WORDS
    ]
