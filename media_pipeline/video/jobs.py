"""The job store: why re-running a brief never pays twice.

Every clip request has a fingerprint (provider, model, prompt, shape, length,
seed, start-image hash, attempt). The store (`jobs.json`, rewritten atomically
after every change) remembers, per fingerprint, the provider's job id the
moment it is known, and the finished file once it is verified. On a re-run:

- finished and the file is still there  -> reuse it, $0
- submitted but not finished            -> poll the SAME job, never resubmit
- submit was "unknown" (the connection dropped after sending) -> stop and ask:
  the provider may have queued and billed it, and fal/most video APIs have no
  idempotency key, so a blind resubmit could pay twice. `--resubmit-unknown`
  is the explicit override.

The store lives outside the run folder (default `out/video-jobs.json`) so it
works across runs.
"""
from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:  # a real file lock, so a webhook process and the runner never overwrite each other
    import fcntl
except ImportError:  # pragma: no cover (Windows: in-process lock only)
    fcntl = None

SUBMITTED, DONE, FAILED, UNKNOWN, REJECTED = "submitted", "done", "failed", "unknown", "rejected"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class JobStore:
    """Every write takes a file lock, re-reads the file and merges, so two processes (the runner
    and a webhook receiver) never drop each other's records."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {"jobs": {}, "webhooks_seen": []}
        self._reload()

    def _reload(self) -> None:
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        self.data.setdefault("jobs", {})
        self.data.setdefault("webhooks_seen", [])

    @contextmanager
    def _locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, open(self.path.with_suffix(".lock"), "a") as lf:
            if fcntl:
                fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                self._reload()
                yield
                self.save()
            finally:
                if fcntl:
                    fcntl.flock(lf, fcntl.LOCK_UN)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def get(self, key: str) -> Optional[dict]:
        self._reload()
        return self.data["jobs"].get(key)

    def put(self, key: str, **fields) -> dict:
        with self._locked():
            rec = self.data["jobs"].setdefault(key, {"created_at": _now()})
            rec.update(fields, updated_at=_now())
            return dict(rec)

    def find_by_job_id(self, job_id: str) -> Optional[tuple]:
        self._reload()
        for key, rec in self.data["jobs"].items():
            if rec.get("job_id") == job_id:
                return key, rec
        return None

    def reusable_file(self, key: str) -> Optional[Path]:
        rec = self.get(key)
        if rec and rec.get("status") == DONE and rec.get("file") and Path(rec["file"]).exists():
            return Path(rec["file"])
        return None

    def mark_webhook(self, request_id: str) -> bool:
        """True the first time a webhook for this request id arrives, False for a repeat."""
        with self._locked():
            if request_id in self.data["webhooks_seen"]:
                return False
            self.data["webhooks_seen"].append(request_id)
            self.data["webhooks_seen"] = self.data["webhooks_seen"][-5000:]
            return True
