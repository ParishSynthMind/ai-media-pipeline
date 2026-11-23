"""Audio checks with ffprobe/ffmpeg: length, loudness, clipping, silence, plus metadata labels.

Used by the music module (is this a real clip of the asked length that is not clipped or
silent?) and the avatar module (does the talking-head clip carry its speech, at a sane level?).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

from .video.ffmpeg import FFmpegError, run

MEAN_RE = re.compile(r"mean_volume:\s*(-?[\d.]+|-inf) dB")
MAX_RE = re.compile(r"max_volume:\s*(-?[\d.]+|-inf) dB")
SILENCE_RE = re.compile(r"silence_duration:\s*([\d.]+)")


@dataclass
class AudioProbe:
    duration: float
    codec: str
    sample_rate: int
    channels: int

    def to_dict(self) -> dict:
        return asdict(self)


def probe_audio(path) -> AudioProbe:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
              timeout=60)
    data = json.loads(out.stdout or "{}")
    stream = next((s for s in data.get("streams") or [] if s.get("codec_type") == "audio"), None)
    if stream is None:
        raise FFmpegError(f"{Path(path).name} has no audio stream")
    duration = float((data.get("format") or {}).get("duration") or stream.get("duration") or 0.0)
    return AudioProbe(round(duration, 3), str(stream.get("codec_name") or ""), int(stream.get("sample_rate") or 0),
                      int(stream.get("channels") or 0))


def _db(m) -> float:
    return -200.0 if (m is None or m.group(1) == "-inf") else float(m.group(1))


def levels(path) -> dict:
    """mean and peak level in dBFS (ffmpeg volumedetect) and seconds of silence below -50 dB."""
    vol = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "volumedetect",
               "-f", "null", "-"]).stderr
    sil = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af",
               "silencedetect=noise=-50dB:d=0.5", "-f", "null", "-"]).stderr
    return {"mean_db": _db(MEAN_RE.search(vol)), "peak_db": _db(MAX_RE.search(vol)),
            "silent_seconds": round(sum(float(x) for x in SILENCE_RE.findall(sil)), 3)}


@dataclass
class AudioCheck:
    ok: bool
    problems: List[str]
    probe: Optional[dict] = None
    levels: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def check_audio(path, expected_seconds: Optional[float] = None, tolerance: float = 1.0,
                quiet_db: float = -40.0, clip_db: float = -0.1, max_silent_fraction: float = 0.5) -> AudioCheck:
    """Fails on: no audio stream, wrong length, nearly silent, peaks at full scale (likely clipped),
    or more than half of the clip silent."""
    try:
        p = probe_audio(path)
    except FFmpegError as e:
        return AudioCheck(False, [f"unreadable: {e}"])
    problems: List[str] = []
    if expected_seconds is not None and abs(p.duration - expected_seconds) > tolerance:
        problems.append(f"length {p.duration:.2f}s, asked for {expected_seconds:.2f}s")
    lv = levels(path)
    if lv["mean_db"] < quiet_db:
        problems.append(f"nearly silent: mean {lv['mean_db']:.1f} dB")
    if lv["peak_db"] >= clip_db:
        problems.append(f"peaks at {lv['peak_db']:.1f} dBFS: likely clipped")
    if p.duration and lv["silent_seconds"] / p.duration > max_silent_fraction:
        problems.append(f"{lv['silent_seconds']:.1f}s of {p.duration:.1f}s is silence")
    return AudioCheck(not problems, problems, p.to_dict(), lv)


def write_audio_metadata(src, dst, metadata: dict) -> Path:
    """Copy an audio file without re-encoding, adding container tags (ID3 for MP3, INFO for WAV)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:a", "-c", "copy"]
    for k, v in metadata.items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd.append(str(dst))
    run(cmd)
    return Path(dst)


LUFS_RE = re.compile(r"I:\s+(-?[\d.]+) LUFS")


def loudness_lufs(path) -> float:
    """Integrated loudness (EBU R128) of the file's audio."""
    err = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af", "ebur128",
               "-f", "null", "-"]).stderr
    found = LUFS_RE.findall(err)
    if not found:
        raise FFmpegError(f"no loudness reading for {Path(path).name}")
    return float(found[-1])


def normalize_loudness(src, dst, target_lufs: float = -14.0, true_peak: float = -1.0) -> Path:
    """Bring the audio to a target loudness (-14 LUFS: YouTube/TikTok/Instagram) without clipping.
    Video, if any, is copied untouched; only the audio is re-encoded."""
    is_video = Path(src).suffix.lower() in (".mp4", ".mov", ".m4v")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map_metadata", "0",
           "-af", f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11", "-ar", "48000"]
    cmd += ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart+use_metadata_tags"] if is_video else []
    cmd.append(str(dst))
    run(cmd)
    return Path(dst)


def sniff_audio_ext(data: bytes) -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ".wav"
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ".mp3"
    if data[:4] == b"fLaC":
        return ".flac"
    if data[:4] == b"OggS":
        return ".ogg"
    if data[4:8] == b"ftyp":
        return ".m4a"
    return ".bin"
