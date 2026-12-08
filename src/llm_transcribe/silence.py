"""Local silence detection from per-second loudness.

Models can invent speech for silent audio: in a test recording with 5 min of digital silence after
a meeting, the silent chunk came back with 9 invented lines, finish_reason=stop. So silence is
decided locally, never by the model:

- each second's RMS level (dBFS) is measured once for the whole recording;
- a second has *sound* if it is above ``threshold = max(SILENCE_FLOOR_DBFS, speech_level -
  SILENCE_REL_DB)``, where ``speech_level`` is the recording's 90th-percentile second. The floor
  keeps quiet speech (a far-away laptop mic at -46 dBFS median, -50 dBFS quiet passages) as sound;
  the relative part ignores room noise in loud recordings;
- a span with fewer than ``SILENT_MAX_SOUND_SECONDS`` sound seconds is silent: such chunks are
  not sent, and silent tails excuse a chunk that stops early;
- runs of >= ``SILENT_STRETCH_SECONDS`` silent seconds are where no line should start; lines
  inside them are flagged (``lines_in_silence``), not deleted.
"""

import math
from typing import List, Optional, Sequence, Tuple

from . import defaults


def loudness_per_second(audio) -> List[Optional[float]]:
    """RMS level of each whole second of a pydub AudioSegment, in dBFS (None = digital silence)."""
    # RMS over all channels (no downmix copy of an hour of 48 kHz audio)
    levels: List[Optional[float]] = []
    for start_ms in range(0, len(audio), 1000):
        level = audio[start_ms:start_ms + 1000].dBFS
        levels.append(None if math.isinf(level) else round(level, 1))
    return levels


class SilenceMap:
    """Answers "is there sound here?" for absolute time ranges of a recording."""

    def __init__(
        self,
        levels: Sequence[Optional[float]],
        floor_dbfs: float = defaults.SILENCE_FLOOR_DBFS,
        rel_db: float = defaults.SILENCE_REL_DB,
    ):
        self.levels = list(levels)
        finite = sorted(level for level in self.levels if level is not None)
        self.speech_level = finite[int(0.9 * (len(finite) - 1))] if finite else None
        self.threshold = floor_dbfs if self.speech_level is None else max(floor_dbfs, self.speech_level - rel_db)
        self.sound = [level is not None and level > self.threshold for level in self.levels]

    def info(self) -> dict:
        return {
            "speech_level_dbfs": self.speech_level,
            "threshold_dbfs": self.threshold,
            "floor_dbfs": defaults.SILENCE_FLOOR_DBFS,
            "rel_db": defaults.SILENCE_REL_DB,
            "silent_max_sound_seconds": defaults.SILENT_MAX_SOUND_SECONDS,
            "silent_stretch_seconds": defaults.SILENT_STRETCH_SECONDS,
        }

    def sound_seconds(self, start: float, end: float) -> int:
        lo, hi = max(0, int(math.floor(start))), min(len(self.sound), int(math.ceil(end)))
        return sum(self.sound[lo:hi])

    def is_silent(self, start: float, end: float) -> bool:
        return self.sound_seconds(start, end) < defaults.SILENT_MAX_SOUND_SECONDS

    def silent_stretches(self, min_seconds: int = defaults.SILENT_STRETCH_SECONDS) -> List[Tuple[int, int]]:
        stretches, run_start = [], None
        for i, has_sound in enumerate(self.sound + [True]):
            if not has_sound and run_start is None:
                run_start = i
            elif has_sound and run_start is not None:
                if i - run_start >= min_seconds:
                    stretches.append((run_start, i))
                run_start = None
        return stretches

    def lines_in_silence(self, timestamps: Sequence[float], margin: float = defaults.SILENT_STRETCH_MARGIN_SECONDS) -> List[float]:
        """Timestamps that fall inside a long silent stretch (allowing for timestamp drift)."""
        stretches = self.silent_stretches()
        return [ts for ts in timestamps if any(a + margin <= ts <= b - margin for a, b in stretches)]
