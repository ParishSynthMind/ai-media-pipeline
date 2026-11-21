"""The interface every video backend implements.

Video APIs are asynchronous everywhere: you submit a job, get an id back, and
poll (or get a webhook) until the clip is ready, then download it. The runner
(`media_pipeline.video.runner`) owns the cost cap, the job store that makes
re-runs safe, polling with a timeout, verification and the manifest; a
provider only has to speak its API.
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

ASPECT_RATIOS = {"16:9": 16 / 9, "9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "21:9": 21 / 9}

# Job states the runner understands. Providers map their own words onto these.
QUEUED, RUNNING, SUCCEEDED, FAILED = "queued", "running", "succeeded", "failed"


@dataclass
class VideoRequest:
    prompt: str
    aspect_ratio: str = "16:9"
    duration_seconds: float = 5.0
    resolution: str = "768p"
    seed: Optional[int] = None
    negative_prompt: Optional[str] = None  # sent only to models that take one
    start_image: Optional[bytes] = None  # first frame, for image-to-video
    start_image_mime: str = "image/png"
    generate_audio: bool = False
    shot_id: str = ""
    attempt: int = 1

    @property
    def is_image_to_video(self) -> bool:
        return self.start_image is not None

    def fingerprint(self, provider: str, model: str) -> str:
        """Same request to the same model = same fingerprint. The job store keys on this,
        so re-running a brief never pays twice for a clip it already has."""
        data = {
            "provider": provider, "model": model, "prompt": self.prompt, "aspect_ratio": self.aspect_ratio,
            "duration": round(float(self.duration_seconds), 2), "resolution": self.resolution,
            "seed": self.seed, "negative": self.negative_prompt, "audio": self.generate_audio, "attempt": self.attempt,
            "start_image": hashlib.sha256(self.start_image).hexdigest() if self.start_image else None,
        }
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:24]


@dataclass
class VideoJob:
    job_id: str
    status: str  # one of QUEUED, RUNNING, SUCCEEDED, FAILED
    video_url: Optional[str] = None
    error: Optional[str] = None
    queue_position: Optional[int] = None
    raw: dict = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.status in (SUCCEEDED, FAILED)


class VideoProvider(ABC):
    name = "video-base"
    model = ""

    @abstractmethod
    def estimate_cost(self, request: VideoRequest) -> float:
        """Worst-case USD for one clip, known BEFORE submitting (the cost cap uses this)."""

    @abstractmethod
    def submit(self, request: VideoRequest, webhook_url: Optional[str] = None) -> str:
        """Start a render job; return its id. Raise a ProviderError subclass on failure."""

    @abstractmethod
    def poll(self, job_id: str) -> VideoJob:
        """Current state of a job. A finished job carries video_url (or error)."""

    @abstractmethod
    def download(self, job: VideoJob) -> bytes:
        """Fetch the finished clip's bytes."""

    def actual_cost(self, request: VideoRequest, measured_seconds: Optional[float]) -> float:
        """USD actually charged for a finished clip; per-second providers bill on the real length."""
        return self.estimate_cost(request)

    def check_request(self, request: VideoRequest) -> None:
        """Raise ValueError for a request this model cannot do (before any money is spent)."""
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} is not one of {', '.join(ASPECT_RATIOS)}")
        if request.duration_seconds <= 0:
            raise ValueError("duration must be positive")
