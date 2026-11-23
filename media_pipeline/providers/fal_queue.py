"""A small fal.ai queue client shared by the avatar and music providers.

Same queue API as `fal_video` (submit -> status -> result, status and result on {owner}/{app}),
but model-agnostic: the caller passes an endpoint id and the model's own input body, and gets
fal's result JSON back.

Paying twice is the risk to design around: fal has no idempotency key, so a submit whose
connection dropped AFTER sending may already be queued (and billed). That case raises a
non-retryable error telling the operator to check the fal dashboard; only an HTTP answer that
proves the job was not taken (429, 5xx) is retried.
"""
from __future__ import annotations

import base64
import logging
import time
from typing import Callable, Optional, Tuple

import requests

from ..retry import call_with_retries
from .base import AuthenticationError, ProviderError, TransientProviderError
from .fal_video import QUEUE_BASE, _error_text, owner_app, raise_for_status

log = logging.getLogger(__name__)


class SubmitUnknownError(ProviderError):
    """The submit request may or may not have reached fal. Not retried: it could pay twice."""


class FalQueue:
    def __init__(self, api_key: str, session: Optional[requests.Session] = None, timeout: float = 60.0,
                 retries: int = 3, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        if not api_key:
            raise AuthenticationError("FAL_KEY is not set (or FAL_KEYCHAIN_SERVICE points nowhere)")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        self.clock = clock

    def _headers(self) -> dict:
        return {"Authorization": f"Key {self.api_key}", "Content-Type": "application/json"}

    def submit(self, endpoint: str, body: dict) -> str:
        def once() -> str:
            try:
                resp = self.session.post(f"{QUEUE_BASE}/{endpoint}", json=body, headers=self._headers(),
                                         timeout=self.timeout)
            except requests.RequestException as e:
                raise SubmitUnknownError(f"fal submit to {endpoint}: no answer ({e}); the job may be queued "
                                         "and billed: check the fal dashboard before running again") from e
            raise_for_status(resp, f"submit {endpoint}")
            rid = (resp.json() or {}).get("request_id")
            if not rid:
                raise ProviderError(f"fal submit {endpoint}: no request_id in reply")
            return rid

        return call_with_retries(once, retries=self.retries, sleep=self.sleep)

    def _get(self, url: str, what: str):
        try:
            return self.session.get(url, headers=self._headers(), timeout=self.timeout)
        except requests.RequestException as e:
            raise TransientProviderError(f"fal {what}: network error: {e}") from e

    def status(self, endpoint: str, rid: str) -> dict:
        resp = self._get(f"{QUEUE_BASE}/{owner_app(endpoint)}/requests/{rid}/status", "status")
        raise_for_status(resp, "status")
        return resp.json() or {}

    def result(self, endpoint: str, rid: str) -> dict:
        resp = self._get(f"{QUEUE_BASE}/{owner_app(endpoint)}/requests/{rid}", "result")
        if resp.status_code in (400, 422):  # finished but failed: safety filter or bad input
            raise ProviderError(f"fal {endpoint} job {rid} failed: {_error_text(resp)}",
                                status_code=resp.status_code)
        raise_for_status(resp, "result")
        return resp.json() or {}

    def wait(self, endpoint: str, rid: str, poll_interval: float = 3.0, poll_timeout: float = 900.0) -> dict:
        """Poll until the job is done and return its result JSON. Polling is free; it is retried."""
        deadline = self.clock() + poll_timeout
        while True:
            data = call_with_retries(lambda: self.status(endpoint, rid), retries=self.retries, sleep=self.sleep)
            state = data.get("status")
            if state == "COMPLETED":
                if data.get("error"):
                    raise ProviderError(f"fal {endpoint} job {rid} failed: {str(data['error'])[:300]}")
                return call_with_retries(lambda: self.result(endpoint, rid), retries=self.retries,
                                         sleep=self.sleep)
            if state not in ("IN_QUEUE", "IN_PROGRESS"):
                raise ProviderError(f"fal status: unexpected status {state!r}")
            if self.clock() >= deadline:
                raise TransientProviderError(f"fal {endpoint} job {rid} still {state} after {poll_timeout:.0f}s "
                                             "(it may still finish and bill; check the dashboard)")
            self.sleep(poll_interval)

    def run(self, endpoint: str, body: dict, poll_interval: float = 3.0,
            poll_timeout: float = 900.0) -> Tuple[str, dict]:
        rid = self.submit(endpoint, body)
        log.info("fal %s: queued %s", endpoint, rid)
        return rid, self.wait(endpoint, rid, poll_interval, poll_timeout)

    def download(self, url: str) -> bytes:
        if url.startswith("data:"):
            return base64.b64decode(url.split(",", 1)[1])

        def once() -> bytes:
            try:
                resp = self.session.get(url, timeout=max(self.timeout, 120))
            except requests.RequestException as e:
                raise TransientProviderError(f"fal download: network error: {e}") from e
            raise_for_status(resp, "download")
            if not resp.content:
                raise TransientProviderError("fal download: empty file")
            return resp.content

        return call_with_retries(once, retries=self.retries, sleep=self.sleep)


def file_url(result: dict, *keys: str) -> Optional[str]:
    """The url of the first File field present in a fal result ('audio', 'audio_file', 'video'...)."""
    for k in keys:
        f = result.get(k)
        if isinstance(f, dict) and f.get("url"):
            return f["url"]
    return None
