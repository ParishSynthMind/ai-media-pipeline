"""Failure alerts and a heartbeat, so a run that breaks (or quietly makes nothing) is never silent.

- ALERT_WEBHOOK_URL: a run that did not complete, or completed with 0 clips, POSTs a short JSON
  message there (Slack/Teams/Discord-style `{"text": ...}`; most chat tools accept it).
- HEARTBEAT_URL: a run that completed with at least one clip pings it (Healthchecks.io style:
  GET <url> on success, GET <url>/fail on failure), so a dead-man's switch notices a job that
  stopped running at all.
Both are optional; a failing alert never hides the original problem (it is logged and the run's
exit code still says what happened).
"""
from __future__ import annotations

import logging
import os
from typing import Optional

import requests

log = logging.getLogger(__name__)


def summarise(manifest: dict) -> str:
    t = manifest.get("totals", {})
    return (f"AI video run {manifest.get('run_id')} ({manifest.get('title')}): {manifest.get('status')}"
            + (f" ({manifest['stop_reason']})" if manifest.get("stop_reason") else "")
            + f". Clips accepted {t.get('accepted', 0)} of {t.get('shots', 0)},"
            + f" cost ${t.get('total_cost_usd', 0):.4f}.")


def is_failure(manifest: dict) -> bool:
    """Not completed, or 'completed' with nothing made (an empty run is an alert, not 'nothing to do')."""
    return manifest.get("status") != "completed" or manifest.get("totals", {}).get("accepted", 0) == 0


def notify(manifest: dict, alert_url: Optional[str] = None, heartbeat_url: Optional[str] = None,
           session=None, timeout: float = 10.0) -> dict:
    alert_url = alert_url if alert_url is not None else os.environ.get("ALERT_WEBHOOK_URL")
    heartbeat_url = heartbeat_url if heartbeat_url is not None else os.environ.get("HEARTBEAT_URL")
    http = session or requests
    failed = is_failure(manifest)
    sent = {"alert": False, "heartbeat": None, "errors": []}
    if failed and alert_url:
        try:
            r = http.post(alert_url, json={"text": summarise(manifest), "status": manifest.get("status"),
                                           "run_id": manifest.get("run_id")}, timeout=timeout)
            sent["alert"] = r.status_code < 400
            if r.status_code >= 400:
                sent["errors"].append(f"alert webhook answered HTTP {r.status_code}")
        except requests.RequestException as e:
            sent["errors"].append(f"alert webhook failed: {e}")
    if heartbeat_url:
        url = heartbeat_url.rstrip("/") + ("/fail" if failed else "")
        try:
            r = http.get(url, timeout=timeout)
            sent["heartbeat"] = "fail" if failed else "ok"
            if r.status_code >= 400:
                sent["errors"].append(f"heartbeat answered HTTP {r.status_code}")
        except requests.RequestException as e:
            sent["errors"].append(f"heartbeat failed: {e}")
    for e in sent["errors"]:
        log.error("%s", e)
    return sent
