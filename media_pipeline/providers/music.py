"""Music providers: text prompt -> short music clip. Interface, fal.ai implementation and an offline mock.

Prices, limits and licence terms were read from each model's own fal page on 23 Nov 2026
(see MUSIC_MODELS). Check them again before quoting a client: they change.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from .base import ProviderError
from .fal_queue import FalQueue, file_url


@dataclass
class MusicRequest:
    prompt: str
    seconds: float
    instrumental: bool = True
    seed: Optional[int] = None


@dataclass
class MusicResult:
    audio: bytes
    cost_usd: float
    job_id: str = ""
    meta: dict = field(default_factory=dict)


class MusicProvider(ABC):
    name = "base"
    model = ""
    licence = ""

    @abstractmethod
    def estimate_cost(self, request: MusicRequest) -> float:
        """Worst-case USD for one generate() call, known before it is made."""

    @abstractmethod
    def generate(self, request: MusicRequest) -> MusicResult:
        """Make one clip. Raise a ProviderError subclass on failure."""

    def check_request(self, request: MusicRequest) -> None:
        if not request.prompt.strip():
            raise ValueError("the music prompt is empty")
        if request.seconds <= 0:
            raise ValueError("seconds must be positive")


@dataclass(frozen=True)
class FalMusicModel:
    key: str
    endpoint: str
    billing: str  # "second" | "minute" | "generation"
    price: float
    min_seconds: float
    max_seconds: float
    duration_param: str = "duration"
    integer_duration: bool = False
    instrumental_param: Optional[str] = None
    output_keys: tuple = ("audio",)
    licence: str = ""
    source: str = ""


MUSIC_MODELS: Dict[str, FalMusicModel] = {
    # fal.ai/models/fal-ai/ace-step/prompt-to-audio (+ fal.ai/pricing.md), read 23 Nov 2026:
    # $0.0002 per second of audio, 5-240 s, `instrumental` switch; page badge "Commercial use".
    "ace-step": FalMusicModel(
        key="ace-step", endpoint="fal-ai/ace-step/prompt-to-audio", billing="second", price=0.0002,
        min_seconds=5, max_seconds=240, instrumental_param="instrumental",
        licence="fal model page badge: Commercial use (ACE-Step is an open-weights model, Apache-2.0)",
        source="fal.ai/models/fal-ai/ace-step/prompt-to-audio/llms.txt + fal.ai/pricing.md (read 2026-11-23)",
    ),
    # fal.ai/models/cassetteai/music-generator (+ pricing.md), read 23 Nov 2026: $0.02 per minute,
    # integer duration 10-180 s, no instrumental switch (it makes instrumentals); badge "Commercial use".
    "cassetteai": FalMusicModel(
        key="cassetteai", endpoint="cassetteai/music-generator", billing="minute", price=0.02,
        min_seconds=10, max_seconds=180, integer_duration=True, output_keys=("audio_file", "audio"),
        licence="fal model page badge: Commercial use (partner model)",
        source="fal.ai/models/cassetteai/music-generator/llms.txt + fal.ai/pricing.md (read 2026-11-23)",
    ),
}
DEFAULT_MUSIC_MODEL = "ace-step"


class FalMusicProvider(MusicProvider):
    name = "fal"

    def __init__(self, api_key: str, model: str = DEFAULT_MUSIC_MODEL, queue: Optional[FalQueue] = None,
                 poll_interval: float = 3.0, poll_timeout: float = 600.0):
        if model not in MUSIC_MODELS:
            raise ValueError(f"unknown fal music model {model!r}; known: {', '.join(MUSIC_MODELS)}")
        self.spec = MUSIC_MODELS[model]
        self.model = model
        self.licence = self.spec.licence
        self.queue = queue or FalQueue(api_key)
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout

    def check_request(self, request: MusicRequest) -> None:
        super().check_request(request)
        s = self.spec
        if not (s.min_seconds <= request.seconds <= s.max_seconds):
            raise ValueError(f"{s.key} makes {s.min_seconds:g}-{s.max_seconds:g} s clips, not {request.seconds:g}")

    def estimate_cost(self, request: MusicRequest) -> float:
        self.check_request(request)
        s = self.spec
        if s.billing == "second":
            return round(s.price * math.ceil(request.seconds), 6)
        if s.billing == "minute":  # assume a started minute is billed in full (the safe side)
            return round(s.price * math.ceil(request.seconds / 60.0), 6)
        return s.price

    def build_input(self, request: MusicRequest) -> dict:
        s = self.spec
        seconds = int(round(request.seconds)) if s.integer_duration else float(request.seconds)
        body: dict = {"prompt": request.prompt, s.duration_param: seconds}
        if s.instrumental_param:
            body[s.instrumental_param] = bool(request.instrumental)
        if request.seed is not None:
            body["seed"] = int(request.seed)
        return body

    def generate(self, request: MusicRequest) -> MusicResult:
        cost = self.estimate_cost(request)
        rid, result = self.queue.run(self.spec.endpoint, self.build_input(request), self.poll_interval,
                                     self.poll_timeout)
        url = file_url(result, *self.spec.output_keys)
        if not url:
            raise ProviderError(f"fal {self.spec.endpoint}: result has no audio url")
        meta = {k: result[k] for k in ("seed", "tags", "lyrics") if k in result}
        return MusicResult(self.queue.download(url), cost, rid, meta)


class MockMusicProvider(MusicProvider):
    """Offline: a soft two-note tone of the asked length, made with ffmpeg. Defects for tests:
    'short' (half length), 'silent', 'clipped' (full-scale square wave), 'fail'."""

    name = "mock"
    model = "mock-tone"
    licence = "mock output, no licence needed"

    def __init__(self, defect: Optional[str] = None, cost: float = 0.0):
        self.defect = defect
        self.cost = cost

    def estimate_cost(self, request: MusicRequest) -> float:
        self.check_request(request)
        return self.cost

    def generate(self, request: MusicRequest) -> MusicResult:
        self.check_request(request)
        if self.defect == "fail":
            raise ProviderError("mock music provider: simulated failure")
        secs = request.seconds / 2 if self.defect == "short" else request.seconds
        if self.defect == "silent":
            src = f"anullsrc=r=44100:cl=stereo,atrim=duration={secs}"
        elif self.defect == "clipped":
            src = f"aevalsrc='if(lt(mod(t*220\\,1)\\,0.5)\\,1\\,-1)':s=44100:d={secs}"
        else:
            src = f"aevalsrc='0.2*sin(2*PI*262*t)+0.15*sin(2*PI*330*t)':s=44100:d={secs}"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mock.wav"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src,
                            str(out)], check=True, capture_output=True, timeout=60)
            return MusicResult(out.read_bytes(), self.cost, "mock-1", {"defect": self.defect})
