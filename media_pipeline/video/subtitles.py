"""Subtitles as a separate SRT file, timed from the real clip lengths. Never burned into the picture.

Uploaded captions let each viewer switch them on or off and help search and
accessibility; text burned into the picture can't be hidden or corrected.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

TIME_RE = re.compile(r"^(\d{2}):(\d{2}):(\d{2}),(\d{3}) --> (\d{2}):(\d{2}):(\d{2}),(\d{3})$")
MAX_LINE = 42  # the usual broadcast/YouTube limit per subtitle line


@dataclass
class Cue:
    index: int
    start: float
    end: float
    text: str


def fmt_time(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def wrap(text: str, width: int = MAX_LINE) -> str:
    """At most two lines of `width` characters, split at a space."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    if len(lines) > 2:
        lines = [lines[0], " ".join(lines[1:])]
    return "\n".join(lines)


def build_cues(items: Sequence[Tuple[Optional[str], float]], gap: float = 0.1, min_show: float = 0.8) -> List[Cue]:
    """items = [(caption or None, clip seconds), ...] in film order."""
    cues, t = [], 0.0
    for caption, seconds in items:
        if caption and caption.strip():
            end = t + max(min_show, seconds - gap)
            cues.append(Cue(len(cues) + 1, round(t, 3), round(min(end, t + seconds), 3), wrap(caption.strip())))
        t += seconds
    return cues


def to_srt(cues: Sequence[Cue]) -> str:
    return "\n".join(f"{c.index}\n{fmt_time(c.start)} --> {fmt_time(c.end)}\n{c.text}\n" for c in cues)


def write_srt(items, path) -> Optional[Path]:
    cues = build_cues(items)
    if not cues:
        return None
    path = Path(path)
    path.write_text(to_srt(cues), encoding="utf-8")
    return path


def parse_srt(text: str) -> List[Cue]:
    """Strict reader, used by the tests to prove the files we write are valid SRT."""
    cues = []
    for block in [b for b in re.split(r"\n\s*\n", text.strip()) if b.strip()]:
        lines = block.strip().split("\n")
        if len(lines) < 3 or not lines[0].isdigit():
            raise ValueError(f"bad SRT block: {block[:60]!r}")
        m = TIME_RE.match(lines[1].strip())
        if not m:
            raise ValueError(f"bad SRT time line: {lines[1]!r}")
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        if end <= start:
            raise ValueError(f"cue {lines[0]} ends before it starts")
        cues.append(Cue(int(lines[0]), start, end, "\n".join(lines[2:])))
    for a, b in zip(cues, cues[1:]):
        if b.start < a.end:
            raise ValueError(f"cues {a.index} and {b.index} overlap")
    return cues
