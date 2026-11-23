"""Talking-avatar providers: a still portrait + speech (an audio file, or text read by a TTS voice)
-> a lip-synced talking-head clip. Interface, fal.ai implementation and an offline mock.

Two paid steps, priced separately so the cost cap can be checked before EACH one:
1. speech (only when text is given): fal Kokoro TTS, billed per 1,000 characters;
2. animation: fal OmniHuman, billed per second of the audio it animates.
Prices and limits were read from each model's own fal page on 23 Nov 2026 (see the tables).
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
from .fal_video import data_uri

# Speech runs slower than this only rarely; estimating with it over-prices a script, never under-prices.
SLOW_WORDS_PER_SECOND = 2.0


@dataclass
class AvatarRequest:
    image: bytes
    image_mime: str = "image/png"
    audio: Optional[bytes] = None  # bring your own voice-over...
    audio_mime: str = "audio/mpeg"
    text: Optional[str] = None  # ...or have it read by a TTS voice
    voice: str = "af_heart"
    resolution: str = "720p"
    prompt: Optional[str] = None  # optional direction ("calm, friendly, looks at camera")
    turbo: bool = False

    def __post_init__(self):
        if (self.audio is None) == (self.text is None):
            raise ValueError("give exactly one of audio or text")
        if self.text is not None and not self.text.strip():
            raise ValueError("the text is empty")


@dataclass
class Speech:
    audio: bytes
    cost_usd: float
    url: Optional[str] = None  # where the provider already holds it (saves an upload)
    job_id: str = ""


@dataclass
class AvatarResult:
    video: bytes
    cost_usd: float
    job_id: str = ""
    billed_seconds: Optional[float] = None
    meta: dict = field(default_factory=dict)


def estimate_speech_seconds(text: str) -> float:
    return round(max(1.0, len(text.split()) / SLOW_WORDS_PER_SECOND), 2)


class AvatarProvider(ABC):
    name = "base"
    model = ""
    tts_model = ""

    @abstractmethod
    def speech_cost(self, text: str) -> float: ...

    @abstractmethod
    def animate_cost(self, audio_seconds: float, request: AvatarRequest) -> float: ...

    @abstractmethod
    def speak(self, request: AvatarRequest) -> Speech: ...

    @abstractmethod
    def animate(self, request: AvatarRequest, speech: Speech, audio_seconds: float) -> AvatarResult: ...

    def max_audio_seconds(self, request: AvatarRequest) -> float:
        return 60.0

    def estimate_cost(self, request: AvatarRequest, audio_seconds: Optional[float] = None) -> float:
        """Worst case before anything is paid: TTS (if text) + animation of the (estimated) audio."""
        if audio_seconds is None:
            audio_seconds = estimate_speech_seconds(request.text or "")
        tts = self.speech_cost(request.text) if request.text is not None else 0.0
        return round(tts + self.animate_cost(audio_seconds, request), 6)


@dataclass(frozen=True)
class FalAvatarModel:
    key: str
    endpoint: str
    price_per_second: float
    max_seconds: Dict[str, float]  # audio limit per resolution
    resolutions: tuple = ()
    supports_prompt: bool = False
    supports_turbo: bool = False
    licence: str = ""
    source: str = ""


AVATAR_MODELS: Dict[str, FalAvatarModel] = {
    # fal.ai/models/fal-ai/bytedance/omnihuman/v1.5/llms.txt, read 23 Nov 2026: $0.16 per second
    # (billing unit "seconds" of the input audio, no minimum), audio under 30 s at 1080p and under
    # 60 s at 720p ("720p generation is faster and higher in quality"); badge "Commercial use".
    "omnihuman-v1.5": FalAvatarModel(
        key="omnihuman-v1.5", endpoint="fal-ai/bytedance/omnihuman/v1.5", price_per_second=0.16,
        max_seconds={"720p": 60.0, "1080p": 30.0}, resolutions=("720p", "1080p"), supports_prompt=True,
        supports_turbo=True, licence="fal model page badge: Commercial use (ByteDance partner model)",
        source="fal.ai/models/fal-ai/bytedance/omnihuman/v1.5/llms.txt (read 2026-11-23)",
    ),
    # fal.ai/models/fal-ai/bytedance/omnihuman/llms.txt, read 23 Nov 2026: $0.14 per second, audio under 30 s.
    "omnihuman": FalAvatarModel(
        key="omnihuman", endpoint="fal-ai/bytedance/omnihuman", price_per_second=0.14,
        max_seconds={"default": 30.0}, licence="fal model page badge: Commercial use",
        source="fal.ai/models/fal-ai/bytedance/omnihuman/llms.txt (read 2026-11-23)",
    ),
}
DEFAULT_AVATAR_MODEL = "omnihuman-v1.5"

# fal.ai/models/fal-ai/kokoro/american-english/llms.txt, read 23 Nov 2026: $0.02 per 1,000 characters,
# 20 voices (af_* female, am_* male), "Commercial use permitted".
KOKORO_ENDPOINT = "fal-ai/kokoro/american-english"
KOKORO_PRICE_PER_1K_CHARS = 0.02


class FalAvatarProvider(AvatarProvider):
    name = "fal"
    tts_model = "kokoro-american-english"

    def __init__(self, api_key: str, model: str = DEFAULT_AVATAR_MODEL, queue: Optional[FalQueue] = None,
                 poll_interval: float = 5.0, poll_timeout: float = 900.0):
        if model not in AVATAR_MODELS:
            raise ValueError(f"unknown fal avatar model {model!r}; known: {', '.join(AVATAR_MODELS)}")
        self.spec = AVATAR_MODELS[model]
        self.model = model
        self.licence = self.spec.licence
        self.queue = queue or FalQueue(api_key)
        self.poll_interval = poll_interval
        self.poll_timeout = poll_timeout

    def max_audio_seconds(self, request: AvatarRequest) -> float:
        lim = self.spec.max_seconds
        return lim.get(request.resolution, lim.get("default", 30.0))

    def speech_cost(self, text: str) -> float:
        return round(KOKORO_PRICE_PER_1K_CHARS * math.ceil(len(text) / 1000.0), 6)

    def animate_cost(self, audio_seconds: float, request: AvatarRequest) -> float:
        if self.spec.resolutions and request.resolution not in self.spec.resolutions:
            raise ValueError(f"{self.model} renders {', '.join(self.spec.resolutions)}, not {request.resolution!r}")
        return round(self.spec.price_per_second * audio_seconds, 6)

    def speak(self, request: AvatarRequest) -> Speech:
        body = {"prompt": request.text, "voice": request.voice, "speed": 1.0}
        rid, result = self.queue.run(KOKORO_ENDPOINT, body, self.poll_interval, self.poll_timeout)
        url = file_url(result, "audio")
        if not url:
            raise ProviderError("fal TTS: result has no audio url")
        return Speech(self.queue.download(url), self.speech_cost(request.text or ""), url, rid)

    def build_input(self, request: AvatarRequest, speech: Speech) -> dict:
        body = {"image_url": data_uri(request.image, request.image_mime),
                "audio_url": speech.url or data_uri(speech.audio, request.audio_mime)}
        if self.spec.resolutions:
            body["resolution"] = request.resolution
        if self.spec.supports_prompt and request.prompt:
            body["prompt"] = request.prompt
        if self.spec.supports_turbo:
            body["turbo_mode"] = bool(request.turbo)
        return body

    def animate(self, request: AvatarRequest, speech: Speech, audio_seconds: float) -> AvatarResult:
        rid, result = self.queue.run(self.spec.endpoint, self.build_input(request, speech), self.poll_interval,
                                     self.poll_timeout)
        url = file_url(result, "video")
        if not url:
            raise ProviderError(f"fal {self.spec.endpoint}: result has no video url")
        billed = result.get("duration")
        seconds = float(billed) if isinstance(billed, (int, float)) and billed > 0 else audio_seconds
        return AvatarResult(self.queue.download(url), round(self.spec.price_per_second * seconds, 6), rid,
                            billed_seconds=billed if isinstance(billed, (int, float)) else None)


class MockAvatarProvider(AvatarProvider):
    """Offline: TTS is a tone as long as the text would take to say; the 'avatar' is the still with a
    slow zoom and the audio laid under it (no real lip sync). Defects for tests: 'no_audio', 'short',
    'tts_fail', 'fail'."""

    name = "mock"
    model = "mock-avatar"
    tts_model = "mock-tts"
    licence = "mock output, no licence needed"

    def __init__(self, defect: Optional[str] = None, cost_per_second: float = 0.0):
        self.defect = defect
        self.cost_per_second = cost_per_second

    def speech_cost(self, text: str) -> float:
        return 0.0

    def animate_cost(self, audio_seconds: float, request: AvatarRequest) -> float:
        return round(self.cost_per_second * audio_seconds, 6)

    def speak(self, request: AvatarRequest) -> Speech:
        if self.defect == "tts_fail":
            raise ProviderError("mock TTS: simulated failure")
        secs = estimate_speech_seconds(request.text or "") * 0.8
        src = f"aevalsrc='0.3*sin(2*PI*180*t)*(0.6+0.4*sin(2*PI*3*t))':s=24000:d={secs}"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "speech.wav"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, str(out)],
                           check=True, capture_output=True, timeout=60)
            return Speech(out.read_bytes(), 0.0, None, "mock-tts-1")

    def animate(self, request: AvatarRequest, speech: Speech, audio_seconds: float) -> AvatarResult:
        if self.defect == "fail":
            raise ProviderError("mock avatar: simulated failure")
        secs = audio_seconds / 2 if self.defect == "short" else audio_seconds
        with tempfile.TemporaryDirectory() as tmp:
            img, aud, out = Path(tmp) / "face.png", Path(tmp) / "speech.audio", Path(tmp) / "out.mp4"
            img.write_bytes(request.image)
            aud.write_bytes(speech.audio)
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-loop", "1", "-i", str(img)]
            if self.defect != "no_audio":
                cmd += ["-i", str(aud)]
            cmd += ["-t", f"{secs:.3f}", "-vf",
                    "scale=512:-2,zoompan=z='1+0.002*on':d=1:s=512x512:fps=25,format=yuv420p",
                    "-c:v", "libx264", "-preset", "ultrafast"]
            cmd += ["-an"] if self.defect == "no_audio" else ["-c:a", "aac", "-shortest"]
            cmd.append(str(out))
            subprocess.run(cmd, check=True, capture_output=True, timeout=120)
            return AvatarResult(out.read_bytes(), self.animate_cost(secs, request), "mock-avatar-1")
