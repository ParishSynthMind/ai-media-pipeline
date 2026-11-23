"""A cheap, explainable lip-sync check: does the mouth move when the voice is loud?

For every video frame it measures how much the mouth area changes (mean pixel difference from
the previous frame, in a box you give) and how loud the audio is over that frame (RMS). It then
correlates the two at offsets of -8..+8 frames. In a well-synced talking head the best match is
near zero offset, with the mouth leading the sound slightly (lips shape a sound before it is
heard, typically 40-80 ms). A clip whose mouth does not follow the voice scores near 0 everywhere.

It is a screening number, not a broadcast measurement: head movement adds noise, so a person
still watches the clip. No numpy needed: frames come from ffmpeg as raw grey pixels.
"""
from __future__ import annotations

import math
import struct
import subprocess
from typing import List, Sequence, Tuple

from .video.ffmpeg import probe, run

GOOD_CORRELATION = 0.35
MAX_LEAD_MS = 200  # mouth ahead of the voice by more than this, or behind by any real amount, is suspect


def _corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da and db else 0.0


def series(path, box: Tuple[int, int, int, int], small: Tuple[int, int] = (80, 52),
           sample_rate: int = 8000) -> Tuple[List[float], List[float], float]:
    """(mouth motion per frame, audio RMS per frame, fps)."""
    x, y, w, h = box
    fps = probe(path).fps or 25.0
    sw, sh = small
    raw = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vf",
                          f"crop={w}:{h}:{x}:{y},scale={sw}:{sh},format=gray", "-f", "rawvideo", "-"],
                         capture_output=True, check=True, timeout=300).stdout
    size = sw * sh
    frames = [raw[i * size:(i + 1) * size] for i in range(len(raw) // size)]
    motion = [0.0] + [sum(abs(p - q) for p, q in zip(frames[i], frames[i - 1])) / size
                      for i in range(1, len(frames))]
    pcm = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-vn", "-ac", "1",
                          "-ar", str(sample_rate), "-f", "s16le", "-"], capture_output=True, check=True,
                         timeout=300).stdout
    samples = struct.unpack(f"<{len(pcm) // 2}h", pcm[: len(pcm) // 2 * 2])
    per = max(1, int(round(sample_rate / fps)))
    rms = []
    for i in range(len(frames)):
        chunk = samples[i * per:(i + 1) * per]
        rms.append(math.sqrt(sum(s * s for s in chunk) / len(chunk)) if chunk else 0.0)
    return motion, rms, fps


def lipsync_report(path, box: Tuple[int, int, int, int], max_lag: int = 8) -> dict:
    run(["ffprobe", "-v", "error", str(path)])  # fail early and clearly on an unreadable file
    motion, rms, fps = series(path, box)
    by_lag = {}
    for lag in range(-max_lag, max_lag + 1):
        a, b = (motion[lag:], rms) if lag >= 0 else (motion, rms[-lag:])
        by_lag[lag] = round(_corr(a, b), 3)
    best_lag = max(by_lag, key=by_lag.get)
    # best_lag < 0: motion at frame t matches the sound at t + |lag|, i.e. the mouth LEADS the voice
    lead_ms = round(-best_lag * 1000 / fps)
    loud = sorted(rms)[len(rms) // 2] if rms else 0
    speaking = [m for m, r in zip(motion, rms) if r > loud * 0.5 and r > 100]
    quiet = [m for m, r in zip(motion, rms) if not (r > loud * 0.5 and r > 100)]
    ok = by_lag[best_lag] >= GOOD_CORRELATION and -40 <= lead_ms <= MAX_LEAD_MS
    return {"ok": ok, "best_correlation": by_lag[best_lag], "mouth_leads_voice_ms": lead_ms, "fps": fps,
            "frames": len(motion), "mouth_box": list(box), "correlation_by_lag_frames": by_lag,
            "mouth_motion_speaking": round(sum(speaking) / len(speaking), 2) if speaking else None,
            "mouth_motion_quiet": round(sum(quiet) / len(quiet), 2) if quiet else None,
            "rule": f"pass if best correlation >= {GOOD_CORRELATION} and the mouth leads the voice by "
                    f"0-{MAX_LEAD_MS} ms (40 ms slack the other way)"}
