"""Receiving fal's webhook (`?fal_webhook=<url>` on submit).

fal POSTs `{"request_id", "gateway_request_id", "status": "OK"|"ERROR", "payload"}` when a job
ends, and may deliver the same callback more than once. This handler:

- drops repeats by request_id (the job store remembers what it has seen);
- NEVER trusts the payload's video URL or status. It only marks the job as "webhook received";
  the runner then fetches the result from fal's API with our own key. A forged or replayed
  webhook can therefore at most trigger one extra status call, never a fake clip or a charge.
- answers fast (record and return), as a webhook endpoint should.

Plug `handle_fal_webhook` into any web framework route; no server is shipped in this repo.
"""
from __future__ import annotations

import json
from typing import Union

from .jobs import JobStore

MAX_BODY = 1_000_000


def handle_fal_webhook(body: Union[bytes, str, dict], store: JobStore) -> dict:
    if isinstance(body, (bytes, str)):
        if len(body) > MAX_BODY:
            return {"http_status": 413, "action": "rejected", "reason": "body too large"}
        try:
            body = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return {"http_status": 400, "action": "rejected", "reason": "not JSON"}
    if not isinstance(body, dict) or not isinstance(body.get("request_id"), str) or not body["request_id"]:
        return {"http_status": 400, "action": "rejected", "reason": "no request_id"}
    rid = body["request_id"]
    found = store.find_by_job_id(rid)
    if found is None:
        return {"http_status": 200, "action": "ignored_unknown_job", "request_id": rid}
    if not store.mark_webhook(rid):
        return {"http_status": 200, "action": "ignored_duplicate", "request_id": rid}
    key, _rec = found
    hint = "OK" if body.get("status") == "OK" else "ERROR"
    store.put(key, webhook_received=True, webhook_status_hint=hint)
    return {"http_status": 200, "action": "recorded", "request_id": rid, "fingerprint": key,
            "next": "the runner fetches the result from fal's API; the payload itself is not trusted"}
