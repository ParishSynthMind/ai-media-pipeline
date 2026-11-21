"""fal.ai video provider (queue API), for text-to-video and image-to-video.

fal hosts many video models (MiniMax, Kling, Seedance, PixVerse, Wan...) behind
one key and one queue API, so a model is one entry in MODELS: its endpoint ids,
its per-second prices and what it accepts. Prices and parameters were read from
each model's own fal page on 21 Nov 2026 (see MODELS); check them again before
quoting a client, they change.

Queue API (fal.ai/docs/model-apis/model-endpoints/queue, read 21 Nov 2026):
- submit:  POST https://queue.fal.run/{model-endpoint}            -> request_id
- status:  GET  https://queue.fal.run/{owner}/{app}/requests/{id}/status
           IN_QUEUE | IN_PROGRESS | COMPLETED
- result:  GET  https://queue.fal.run/{owner}/{app}/requests/{id}
Status and result use only {owner}/{app}, NOT the full endpoint path: the full
path answers 405. Webhooks: `?fal_webhook=<url>` on submit.
Auth header: `Authorization: Key <FAL_KEY>`.
"""
from __future__ import annotations

import base64
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from urllib.parse import quote

import requests

from .base import (
    AuthenticationError,
    ContentRejectedError,
    InsufficientFundsError,
    ProviderError,
    TransientProviderError,
)
from .video import FAILED, QUEUED, RUNNING, SUCCEEDED, VideoJob, VideoProvider, VideoRequest

log = logging.getLogger(__name__)

QUEUE_BASE = "https://queue.fal.run"


@dataclass(frozen=True)
class FalVideoModel:
    key: str
    text_to_video: str
    image_to_video: str
    price_per_second: Dict[str, float]  # by resolution, USD, standard (non-promo) price
    resolutions: Dict[str, str]  # our name -> the value fal expects
    aspect_ratios: Tuple[str, ...]
    min_seconds: float
    max_seconds: float
    overrun_seconds: float = 0.0  # the model may return a little more than asked; it is billed
    audio_always: bool = False
    audio_price_per_second: Dict[str, float] = field(default_factory=dict)
    audio_param: Optional[str] = None  # the input that switches audio on, if it is optional
    negative_prompt: bool = False  # does the model take a negative_prompt input?
    integer_duration: bool = False
    extra_input: Dict[str, object] = field(default_factory=dict)
    source: str = ""


MODELS: Dict[str, FalVideoModel] = {
    # fal.ai/models/minimax/h3-max-turbo/{text,image}-to-video/llms.txt, read 21 Nov 2026:
    # standard rates from 16 Nov 2026 are $0.025 / $0.04 / $0.08 per second at 480p / 768p / 1080p;
    # output "can run up to about 0.7 s longer than requested"; a soundtrack is always generated.
    "minimax-h3-max-turbo": FalVideoModel(
        key="minimax-h3-max-turbo",
        text_to_video="minimax/h3-max-turbo/text-to-video",
        image_to_video="minimax/h3-max-turbo/image-to-video",
        price_per_second={"480p": 0.025, "768p": 0.04, "1080p": 0.08},
        resolutions={"480p": "480P", "768p": "768P", "1080p": "1080P"},
        aspect_ratios=("21:9", "16:9", "4:3", "1:1", "3:4", "9:16"),
        min_seconds=0.92, max_seconds=15.0, overrun_seconds=0.7, audio_always=True,
        extra_input={"prompt_expansion_mode": "disabled"},  # send OUR prompt, not a rewrite
        source="fal.ai/models/minimax/h3-max-turbo/text-to-video/llms.txt (read 2026-11-21)",
    ),
    # fal.ai/models/fal-ai/pixverse/v6/text-to-video/llms.txt, read 21 Nov 2026 (5 s at 720p: $0.225
    # silent, $0.30 with audio). fal.ai/pricing listed a different, lower figure the same day; the
    # model page is used here because it is the one fal bills from. Audio is optional and extra.
    "pixverse-v6": FalVideoModel(
        key="pixverse-v6",
        text_to_video="fal-ai/pixverse/v6/text-to-video",
        image_to_video="fal-ai/pixverse/v6/image-to-video",
        price_per_second={"360p": 0.025, "540p": 0.035, "720p": 0.045, "1080p": 0.09},
        resolutions={"360p": "360p", "540p": "540p", "720p": "720p", "1080p": "1080p"},
        aspect_ratios=("16:9", "4:3", "1:1", "3:4", "9:16", "2:3", "3:2", "21:9"),
        min_seconds=1.0, max_seconds=15.0,
        audio_price_per_second={"360p": 0.01, "540p": 0.01, "720p": 0.015, "1080p": 0.025},
        audio_param="generate_audio_switch", negative_prompt=True, integer_duration=True,
        source="fal.ai/models/fal-ai/pixverse/v6/text-to-video/llms.txt (read 2026-11-21)",
    ),
}
DEFAULT_MODEL = "minimax-h3-max-turbo"


def owner_app(endpoint: str) -> str:
    """'minimax/h3-max-turbo/image-to-video' -> 'minimax/h3-max-turbo' (status/result paths)."""
    parts = endpoint.strip("/").split("/")
    if len(parts) < 2:
        raise ValueError(f"not a fal endpoint id: {endpoint!r}")
    return "/".join(parts[:2])


def data_uri(image: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"


def _error_text(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        return (resp.text or "")[:300]
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):
        return "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)[:300]
    return str(detail or body)[:300]


def raise_for_status(resp, what: str) -> None:
    code = resp.status_code
    if code < 400:
        return
    msg = f"fal {what}: HTTP {code}: {_error_text(resp)}"
    money_words = any(w in msg.lower() for w in ("balance", "exhausted", "insufficient funds", "billing"))
    if code == 402 or (code == 403 and money_words):  # fal locks the account when the balance runs out
        raise InsufficientFundsError(msg, status_code=code)
    if code in (401, 403):
        raise AuthenticationError(msg, status_code=code)
    if code == 422 and any(w in msg.lower() for w in ("safety", "nsfw", "content policy", "flagged")):
        raise ContentRejectedError(msg, status_code=code)
    if code in (408, 409, 425, 429) or code >= 500:
        raise TransientProviderError(msg, status_code=code)
    raise ProviderError(msg, status_code=code)


class FalVideoProvider(VideoProvider):
    name = "fal"

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL, session: Optional[requests.Session] = None,
                 timeout: float = 60.0, enable_safety_checker: bool = True):
        if not api_key:
            raise AuthenticationError("FAL_KEY is not set (or FAL_KEYCHAIN_SERVICE points nowhere)")
        if model not in MODELS:
            raise ValueError(f"unknown fal video model {model!r}; known: {', '.join(MODELS)}")
        self.api_key = api_key
        self.spec = MODELS[model]
        self.model = model
        self.session = session or requests.Session()
        self.timeout = timeout
        self.enable_safety_checker = enable_safety_checker
        self._endpoints: Dict[str, str] = {}  # job id -> endpoint it was submitted to

    # -- pricing -----------------------------------------------------------------
    def _rate(self, request: VideoRequest) -> float:
        rate = self.spec.price_per_second[request.resolution]
        if request.generate_audio and not self.spec.audio_always:
            rate += self.spec.audio_price_per_second.get(request.resolution, 0.0)
        return rate

    def estimate_cost(self, request: VideoRequest) -> float:
        self.check_request(request)
        return round(self._rate(request) * (request.duration_seconds + self.spec.overrun_seconds), 6)

    def actual_cost(self, request: VideoRequest, measured_seconds: Optional[float]) -> float:
        if not measured_seconds:
            return self.estimate_cost(request)
        return round(self._rate(request) * measured_seconds, 6)

    def check_request(self, request: VideoRequest) -> None:
        super().check_request(request)
        s = self.spec
        if request.resolution not in s.price_per_second:
            raise ValueError(f"{s.key} renders {', '.join(s.price_per_second)}, not {request.resolution!r}")
        if request.aspect_ratio not in s.aspect_ratios:
            raise ValueError(f"{s.key} does not do aspect ratio {request.aspect_ratio}")
        if request.generate_audio and not (s.audio_always or s.audio_param):
            raise ValueError(f"{s.key} cannot generate audio")
        if not (s.min_seconds <= request.duration_seconds <= s.max_seconds):
            raise ValueError(f"{s.key} makes {s.min_seconds}-{s.max_seconds} s clips, "
                             f"not {request.duration_seconds}")

    # -- API -----------------------------------------------------------------------
    def _headers(self) -> dict:
        return {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}

    def build_input(self, request: VideoRequest) -> dict:
        duration = request.duration_seconds
        if self.spec.integer_duration:
            duration = int(round(duration))
        body = {"prompt": request.prompt, "duration": duration,
                "resolution": self.spec.resolutions[request.resolution],
                "enable_safety_checker": self.enable_safety_checker}
        body.update(self.spec.extra_input)
        if request.seed is not None:
            body["seed"] = int(request.seed)
        if request.start_image is not None:
            # Image-to-video: the canvas follows the start image, so no aspect_ratio is sent.
            body["image_url"] = data_uri(request.start_image, request.start_image_mime)
        else:
            body["aspect_ratio"] = request.aspect_ratio
        if self.spec.audio_param:
            body[self.spec.audio_param] = bool(request.generate_audio)
        if request.negative_prompt and self.spec.negative_prompt:
            body["negative_prompt"] = request.negative_prompt
        return body

    def endpoint_for(self, request: VideoRequest) -> str:
        return self.spec.image_to_video if request.is_image_to_video else self.spec.text_to_video

    def submit(self, request: VideoRequest, webhook_url: Optional[str] = None) -> str:
        self.check_request(request)
        endpoint = self.endpoint_for(request)
        url = f"{QUEUE_BASE}/{endpoint}"
        if webhook_url:
            url += "?fal_webhook=" + quote(webhook_url, safe="")
        try:
            resp = self.session.post(url, json=self.build_input(request), headers=self._headers(),
                                     timeout=self.timeout)
        except requests.RequestException as e:
            # A dropped connection after sending may still have queued the job. The runner records
            # this as "unknown" and does not blindly resubmit (fal has no idempotency key).
            raise TransientProviderError(f"fal submit: network error: {e}") from e
        raise_for_status(resp, "submit")
        data = resp.json()
        job_id = data.get("request_id")
        if not job_id:
            raise ProviderError(f"fal submit: no request_id in reply: {str(data)[:200]}")
        self._endpoints[job_id] = endpoint
        return job_id

    def remember(self, job_id: str, endpoint: str) -> None:
        """After a restart the runner tells the provider which endpoint an old job belongs to."""
        self._endpoints[job_id] = endpoint

    def _app_for(self, job_id: str) -> str:
        return owner_app(self._endpoints.get(job_id, self.spec.text_to_video))

    def poll(self, job_id: str) -> VideoJob:
        app = self._app_for(job_id)
        try:
            resp = self.session.get(f"{QUEUE_BASE}/{app}/requests/{job_id}/status", headers=self._headers(),
                                    timeout=self.timeout)
        except requests.RequestException as e:
            raise TransientProviderError(f"fal status: network error: {e}") from e
        raise_for_status(resp, "status")
        data = resp.json()
        status = data.get("status")
        if status == "IN_QUEUE":
            return VideoJob(job_id, QUEUED, queue_position=data.get("queue_position"), raw=data)
        if status == "IN_PROGRESS":
            return VideoJob(job_id, RUNNING, raw=data)
        if status != "COMPLETED":
            raise ProviderError(f"fal status: unexpected status {status!r}")
        if data.get("error"):
            return VideoJob(job_id, FAILED, error=str(data["error"])[:300], raw=data)
        return self._result(job_id, app)

    def _result(self, job_id: str, app: str) -> VideoJob:
        try:
            resp = self.session.get(f"{QUEUE_BASE}/{app}/requests/{job_id}", headers=self._headers(),
                                    timeout=self.timeout)
        except requests.RequestException as e:
            raise TransientProviderError(f"fal result: network error: {e}") from e
        if resp.status_code in (400, 422):  # the job finished but failed (safety filter, bad input)
            return VideoJob(job_id, FAILED, error=_error_text(resp), raw={"http_status": resp.status_code})
        raise_for_status(resp, "result")
        data = resp.json()
        video = data.get("video") or {}
        url = video.get("url") if isinstance(video, dict) else None
        if not url:
            return VideoJob(job_id, FAILED, error="fal result has no video url", raw=data)
        return VideoJob(job_id, SUCCEEDED, video_url=url, raw=data)

    def download(self, job: VideoJob) -> bytes:
        if not job.video_url:
            raise ProviderError("no video url to download")
        if job.video_url.startswith("data:"):
            return base64.b64decode(job.video_url.split(",", 1)[1])
        try:
            resp = self.session.get(job.video_url, timeout=max(self.timeout, 120))
        except requests.RequestException as e:
            raise TransientProviderError(f"fal download: network error: {e}") from e
        raise_for_status(resp, "download")
        if not resp.content:
            raise TransientProviderError("fal download: empty file")
        return resp.content
