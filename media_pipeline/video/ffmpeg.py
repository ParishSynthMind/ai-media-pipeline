"""Everything that touches ffmpeg/ffprobe: probe, verify, frames, stitch, metadata label.

ffmpeg must be installed (macOS: `brew install ffmpeg`; Ubuntu: `apt-get install ffmpeg`).
All commands run with an argument list (never a shell string) and a timeout.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from ..providers.video import ASPECT_RATIOS

VIDEO_CODECS = {"h264", "hevc", "vp9", "av1", "mpeg4"}


class FFmpegError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise FFmpegError(f"{tool} is not installed (macOS: brew install ffmpeg; Ubuntu: apt-get install ffmpeg)")


def run(cmd: Sequence[str], timeout: float = 300) -> subprocess.CompletedProcess:
    try:
        out = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise FFmpegError(f"{cmd[0]} is not installed") from e
    except subprocess.TimeoutExpired as e:
        raise FFmpegError(f"{cmd[0]} timed out after {timeout:.0f}s") from e
    if out.returncode != 0:
        raise FFmpegError(f"{cmd[0]} failed: {out.stderr.strip()[-600:]}")
    return out


@dataclass
class Probe:
    duration: float
    width: int
    height: int
    codec: str
    fps: float
    has_audio: bool
    pix_fmt: str = ""
    tags: dict = field(default_factory=dict)

    @property
    def aspect(self) -> float:
        return self.width / self.height if self.height else 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _fps(rate: str) -> float:
    try:
        num, den = rate.split("/")
        return float(num) / float(den) if float(den) else 0.0
    except (ValueError, AttributeError):
        return 0.0


def probe(path) -> Probe:
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
              timeout=60)
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise FFmpegError(f"{Path(path).name} has no video stream")
    fmt = data.get("format") or {}
    duration = float(fmt.get("duration") or video.get("duration") or 0.0)
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    return Probe(duration=round(duration, 3), width=int(video.get("width") or 0), height=int(video.get("height") or 0),
                 codec=str(video.get("codec_name") or ""), fps=round(_fps(video.get("avg_frame_rate", "0/1")), 3),
                 has_audio=any(s.get("codec_type") == "audio" for s in streams),
                 pix_fmt=str(video.get("pix_fmt") or ""), tags=tags)


BLACK_RE = re.compile(r"black_start:(?P<s>[\d.]+)\s+black_end:(?P<e>[\d.]+)")
FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*(?P<d>[\d.]+)")


def black_seconds(path, threshold: float = 0.98, pixel_threshold: float = 0.10) -> float:
    """Total seconds of (near) black picture, from ffmpeg's blackdetect filter."""
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf",
               f"blackdetect=d=0.1:pic_th={threshold}:pix_th={pixel_threshold}", "-an", "-f", "null", "-"])
    return round(sum(float(m["e"]) - float(m["s"]) for m in BLACK_RE.finditer(out.stderr)), 3)


def frozen_seconds(path, noise: float = 0.001, min_duration: float = 0.5) -> float:
    """Total seconds where the picture does not change at all (freezedetect)."""
    out = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vf",
               f"freezedetect=n={noise}:d={min_duration}", "-an", "-f", "null", "-"])
    total = sum(float(m["d"]) for m in FREEZE_DUR_RE.finditer(out.stderr))
    if "freeze_start" in out.stderr and "freeze_end" not in out.stderr.split("freeze_start")[-1]:
        # frozen until the end: freezedetect prints no duration for the last run
        start = float(re.findall(r"freeze_start:\s*([\d.]+)", out.stderr)[-1])
        total += max(0.0, probe(path).duration - start)
    return round(total, 3)


@dataclass
class Verification:
    ok: bool
    problems: List[str]
    probe: Optional[dict]
    black_seconds: float = 0.0
    frozen_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def verify_clip(path, expected_seconds: float, aspect_ratio: Optional[str], min_side: int = 256,
                duration_tolerance: float = 1.0, max_black_fraction: float = 0.25,
                max_frozen_fraction: float = 0.6) -> Verification:
    """Is this file a real, usable clip of the right length and shape?

    A clip fails on: no/unknown video stream, a codec we did not expect, too short or too long,
    the wrong shape (aspect ratio more than 3% off), tiny frames, mostly black picture, or a
    picture that hardly moves (a still delivered as a video).
    `aspect_ratio=None` skips the shape check (image-to-video follows the start image).
    """
    problems: List[str] = []
    try:
        p = probe(path)
    except FFmpegError as e:
        return Verification(False, [f"unreadable: {e}"], None)
    if p.codec not in VIDEO_CODECS:
        problems.append(f"unexpected video codec {p.codec!r}")
    short_by = min(duration_tolerance, max(0.4, 0.2 * expected_seconds))  # 1 s on a 5 s clip, 0.4 s on 2 s
    if p.duration < expected_seconds - short_by:
        problems.append(f"too short: {p.duration:.2f}s, asked for {expected_seconds:.2f}s")
    if p.duration > expected_seconds + duration_tolerance + 0.7:
        problems.append(f"too long: {p.duration:.2f}s, asked for {expected_seconds:.2f}s")
    if min(p.width, p.height) < min_side:
        problems.append(f"too small: {p.width}x{p.height}")
    if aspect_ratio:
        want = ASPECT_RATIOS[aspect_ratio]
        if p.height and abs(p.aspect - want) / want > 0.03:
            problems.append(f"wrong shape: {p.width}x{p.height}, asked for {aspect_ratio}")
    black = frozen = 0.0
    if p.duration > 0:
        black = black_seconds(path)
        if black / p.duration > max_black_fraction:
            problems.append(f"{black:.1f}s of {p.duration:.1f}s is black")
        frozen = frozen_seconds(path)
        if frozen / p.duration > max_frozen_fraction:
            problems.append(f"picture frozen for {frozen:.1f}s of {p.duration:.1f}s")
    return Verification(not problems, problems, p.to_dict(), black, frozen)


def extract_frames(path, out_dir, every_seconds: float = 1.0, width: int = 480) -> List[Path]:
    """One PNG every `every_seconds` (plus the first frame), for QA and contact sheets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path), "-vf",
         f"fps=1/{every_seconds},scale={width}:-2", str(out_dir / "frame_%03d.png")])
    return sorted(out_dir.glob("frame_*.png"))


def target_size(aspect_ratio: str, short_side: int = 720) -> tuple:
    r = ASPECT_RATIOS[aspect_ratio]
    if r >= 1:
        w, h = round(short_side * r), short_side
    else:
        w, h = short_side, round(short_side / r)
    return w + (w % 2), h + (h % 2)


def stitch(clips: Sequence, out_path, aspect_ratio: str, short_side: int = 720, fps: int = 30,
           keep_audio: bool = False, metadata: Optional[dict] = None) -> Path:
    """Join clips into one H.264 MP4 of one size and frame rate.

    Every clip is scaled to fit and padded (never stretched or cropped) to the target size.
    Audio is dropped by default (music-free: clients add licensed music or a voice-over
    themselves); `keep_audio=True` keeps the clips' own sound, adding silence to any clip
    that has none.
    """
    if not clips:
        raise FFmpegError("nothing to stitch")
    w, h = target_size(aspect_ratio, short_side)
    cmd: List[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    probes = []
    for c in clips:
        cmd += ["-i", str(c)]
        probes.append(probe(c))
    parts, labels = [], []
    silent_inputs = 0
    for i, p in enumerate(probes):
        parts.append(f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                     f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,fps={fps},format=yuv420p[v{i}]")
        if keep_audio:
            if p.has_audio:
                parts.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo[a{i}]")
            else:
                silent_inputs += 1
                parts.append(f"anullsrc=r=48000:cl=stereo,atrim=duration={p.duration}[a{i}]")
            labels.append(f"[v{i}][a{i}]")
        else:
            labels.append(f"[v{i}]")
    n = len(clips)
    if keep_audio:
        parts.append("".join(labels) + f"concat=n={n}:v=1:a=1[v][a]")
        maps = ["-map", "[v]", "-map", "[a]", "-c:a", "aac", "-b:a", "160k"]
    else:
        parts.append("".join(labels) + f"concat=n={n}:v=1:a=0[v]")
        maps = ["-map", "[v]", "-an"]
    cmd += ["-filter_complex", ";".join(parts)] + maps
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-movflags", "+faststart+use_metadata_tags"]
    for k, v in (metadata or {}).items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd.append(str(out_path))
    run(cmd, timeout=900)
    return Path(out_path)


def write_metadata(src, dst, metadata: dict, keep_audio: bool = True) -> Path:
    """Copy a clip without re-encoding, adding container metadata tags (title, comment...).

    Only the video stream (and the audio, if kept) is copied: data/timecode streams some models add
    can make the MP4 write fail.
    """
    maps = ["-map", "0:v:0"] + (["-map", "0:a?"] if keep_audio else ["-an"])
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)] + maps + [
        "-c", "copy", "-movflags", "+faststart+use_metadata_tags"]
    for k, v in metadata.items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd.append(str(dst))
    run(cmd)
    return Path(dst)
