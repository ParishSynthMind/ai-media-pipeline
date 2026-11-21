"""A fake video API that makes REAL little MP4s with ffmpeg, offline and free.

It behaves like a hosted queue: submit returns a job id, the job reports
queued, then running, then succeeded after a few polls, and download returns
the file. Text-to-video draws a moving test pattern in the brand colours;
image-to-video slowly zooms into the start image, so the first frame really is
the still. Defects can be injected per shot to prove the verifier catches them:

    black      the clip is a black screen
    frozen     the picture never moves
    short      the clip is 1 second long
    wrong_shape  a square clip when 9:16 or 16:9 was asked for
    fail       the job finishes as failed (e.g. a safety filter)
    stuck      the job never finishes (tests the poll timeout)
    lost       submit raises a network error after the job was created (once)

`shot:defect` applies to every attempt, `shot:defect@2` only to attempt 2.
"""
from __future__ import annotations

import itertools
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .base import TransientProviderError
from .video import ASPECT_RATIOS, FAILED, QUEUED, RUNNING, SUCCEEDED, VideoJob, VideoProvider, VideoRequest

DEFECTS = {"black", "frozen", "short", "wrong_shape", "fail", "stuck", "lost"}
SHORT_SIDE = {"360p": 256, "480p": 256, "540p": 256, "720p": 256, "768p": 256, "1080p": 256}


def parse_video_defects(specs: List[str]) -> Dict[Tuple[str, Optional[int]], str]:
    plan: Dict[Tuple[str, Optional[int]], str] = {}
    for spec in specs or []:
        shot, _, rest = spec.partition(":")
        defect, _, attempt = rest.partition("@")
        if not shot or defect not in DEFECTS:
            raise ValueError(f"bad --inject-video-defect {spec!r}: use SHOT:{'|'.join(sorted(DEFECTS))}[@ATTEMPT]")
        plan[(shot, int(attempt) if attempt else None)] = defect
    return plan


class MockVideoProvider(VideoProvider):
    name = "mock-video"
    model = "mock-video-1"

    def __init__(self, cost_per_second: float = 0.0, polls_to_finish: int = 2,
                 defects: Optional[List[str]] = None, colours: Optional[List[str]] = None, audio: bool = False):
        self.cost_per_second = cost_per_second
        self.polls_to_finish = polls_to_finish
        self.plan = parse_video_defects(defects or [])
        self.colours = colours or ["#1F6F5C", "#F2B134"]
        self.audio = audio  # like MiniMax H3, put a soundtrack on every clip
        self.jobs: Dict[str, dict] = {}
        self.submitted: List[VideoRequest] = []
        self.webhooks: List[Optional[str]] = []
        self._ids = itertools.count(1)
        self._lost_done = set()
        self._tmp = Path(tempfile.mkdtemp(prefix="mock-video-"))

    def defect_for(self, req: VideoRequest) -> Optional[str]:
        return self.plan.get((req.shot_id, req.attempt)) or self.plan.get((req.shot_id, None))

    def estimate_cost(self, request: VideoRequest) -> float:
        self.check_request(request)
        return round(self.cost_per_second * request.duration_seconds, 6)

    def actual_cost(self, request: VideoRequest, measured_seconds: Optional[float]) -> float:
        return round(self.cost_per_second * (measured_seconds or request.duration_seconds), 6)

    def submit(self, request: VideoRequest, webhook_url: Optional[str] = None) -> str:
        self.check_request(request)
        job_id = f"mock-{next(self._ids):04d}"
        self.jobs[job_id] = {"request": request, "polls": 0, "defect": self.defect_for(request)}
        self.submitted.append(request)
        self.webhooks.append(webhook_url)
        if self.jobs[job_id]["defect"] == "lost":
            self.jobs[job_id]["defect"] = None
            if (request.shot_id, request.attempt) in self._lost_done:
                return job_id  # the connection only drops once per shot and attempt
            self._lost_done.add((request.shot_id, request.attempt))
            raise TransientProviderError("mock: connection reset after sending (the job may exist)")
        return job_id

    def poll(self, job_id: str) -> VideoJob:
        job = self.jobs.get(job_id)
        if job is None:
            return VideoJob(job_id, FAILED, error="unknown job id")
        job["polls"] += 1
        if job["defect"] == "stuck" or job["polls"] < self.polls_to_finish:
            return VideoJob(job_id, QUEUED if job["polls"] == 1 else RUNNING, queue_position=0)
        if job["defect"] == "fail":
            return VideoJob(job_id, FAILED, error="mock: content flagged by the safety checker")
        return VideoJob(job_id, SUCCEEDED, video_url=f"mock://{job_id}.mp4")

    def download(self, job: VideoJob) -> bytes:
        info = self.jobs[job.job_id]
        path = self._tmp / f"{job.job_id}.mp4"
        render(info["request"], path, info["defect"], self.colours, audio=self.audio)
        return path.read_bytes()


def _size(req: VideoRequest, defect: Optional[str]) -> Tuple[int, int]:
    side = SHORT_SIDE.get(req.resolution, 256)
    ratio = 1.0 if defect == "wrong_shape" else ASPECT_RATIOS[req.aspect_ratio]
    w, h = (round(side * ratio), side) if ratio >= 1 else (side, round(side / ratio))
    return w + (w % 2), h + (h % 2)


def render(req: VideoRequest, path: Path, defect: Optional[str], colours: List[str], audio: bool = False) -> Path:
    seconds = 1.0 if defect == "short" else req.duration_seconds
    w, h = _size(req, defect)
    fps = 12
    c1 = colours[0].replace("#", "0x")
    c2 = (colours[1] if len(colours) > 1 else colours[0]).replace("#", "0x")
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if defect == "black":
        cmd = base + ["-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r={fps}:d={seconds}"]
    elif defect == "frozen":
        cmd = base + ["-f", "lavfi", "-i", f"color=c={c1}:s={w}x{h}:r={fps}:d={seconds}"]
    elif req.start_image is not None:
        img = path.with_suffix(".start")
        img.write_bytes(req.start_image)
        frames = max(1, int(seconds * fps))
        cmd = base + ["-loop", "1", "-i", str(img), "-t", str(seconds), "-vf",
                      f"scale={w * 2}:{h * 2}:force_original_aspect_ratio=increase,crop={w * 2}:{h * 2},"
                      f"zoompan=z='1+0.25*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
                      f":d=1:s={w}x{h}:fps={fps}"]
    else:
        cmd = base + ["-f", "lavfi", "-i", f"color=c={c1}:s={w}x{h}:r={fps}:d={seconds}",
                      "-f", "lavfi", "-i", f"color=c={c2}:s={max(2, w // 3)}x{max(2, h // 3)}:r={fps}:d={seconds}",
                      "-filter_complex", f"[0][1]overlay=x='(W-w)*t/{seconds}':y='(H-h)/2+(H/4)*sin(t*3)'"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-t", str(seconds), str(path)]
    subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    return path
