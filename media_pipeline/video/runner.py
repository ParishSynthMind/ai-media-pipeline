"""The video run: shot by shot, submit, wait, download, verify, check, label; then stitch and subtitle.

For every shot:
1. Build the prompt (shot + camera + shared style + character look + palette + "no on-screen
   text" + feedback from a rejected attempt). Image-to-video shots get their start still,
   centre-cropped to the brief's shape.
2. Job store: a clip already made for this exact request is reused ($0); a job already
   submitted is polled, never resubmitted; an "unknown" submit stops the run for a decision.
3. Kill switch (VIDEO_GENERATION_DISABLED=1) and the cost cap are checked BEFORE submitting.
4. Submit, record the job id at once, poll with a timeout (transient errors are retried free).
5. Download, then verify with ffprobe/ffmpeg: length, shape, codec, black or frozen picture.
6. Optional Claude review of sampled frames; a rejection feeds the next attempt.
7. Accepted clips are copied to final/clips with the AI-generated metadata label + sidecar.
After all shots: stitch to one MP4 (music-free by default), write the SRT (separate file,
never burned in) from the real clip lengths, a frames contact sheet, and the manifest.
manifest.json is rewritten after every step, so a crash leaves an accurate record.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from PIL import Image, ImageOps

from .. import __version__
from ..pipeline import CostCapReached, Ledger, ManifestWriter
from ..providers.base import AuthenticationError, InsufficientFundsError, ProviderError
from ..providers.video import ASPECT_RATIOS, FAILED, SUCCEEDED, VideoProvider, VideoRequest
from ..retry import call_with_retries
from . import ffmpeg
from .brief import Shot, VideoBrief
from .jobs import DONE, REJECTED, SUBMITTED, UNKNOWN, JobStore
from .jobs import FAILED as JOB_FAILED
from .label import DISCLOSURE, label_metadata, sidecar
from .qa import SkipVideoQA
from .shotlist import build_shot_prompt, prompt_with_avoid
from .subtitles import write_srt

log = logging.getLogger(__name__)

KILL_SWITCH_ENV = "VIDEO_GENERATION_DISABLED"


class NeedsDecision(Exception):
    """A submit's outcome is unknown; resubmitting could pay twice."""


class PollTimeout(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def kill_switch_on() -> bool:
    return os.environ.get(KILL_SWITCH_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def prepare_still(data: bytes, aspect_ratio: str, short_side: int = 768) -> bytes:
    """Centre-crop a still to the brief's shape and save as PNG (strips any metadata)."""
    img = Image.open(io.BytesIO(data))
    img.load()
    img = img.convert("RGB")
    r = ASPECT_RATIOS[aspect_ratio]
    size = (round(short_side * r), short_side) if r >= 1 else (short_side, round(short_side / r))
    size = (size[0] + size[0] % 2, size[1] + size[1] % 2)
    img = ImageOps.fit(img, size, method=Image.LANCZOS, centering=(0.5, 0.5))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def still_from_run(stills_run, asset_id: str) -> Path:
    """The largest accepted final file of `asset_id` in an image run folder."""
    run_dir = Path(stills_run)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    for e in manifest.get("assets", []):
        if e.get("asset_id") == asset_id and e.get("status") == "accepted" and e.get("files"):
            best = max(e["files"], key=lambda f: f.get("width", 0) * f.get("height", 0))
            path = run_dir / best["path"]
            if not path.exists() and (run_dir / Path(best["path"]).name).exists():
                path = run_dir / Path(best["path"]).name  # a copied run folder without final/
            return path
    raise FileNotFoundError(f"no accepted asset {asset_id!r} in {run_dir}/manifest.json")


def resolve_start_image(brief: VideoBrief, shot: Shot, stills_run) -> Optional[bytes]:
    if shot.start_image:
        p = Path(shot.start_image)
        if not p.is_absolute() and brief.base_dir:
            p = Path(brief.base_dir) / p
        return prepare_still(p.read_bytes(), brief.aspect_ratio)
    if shot.from_asset:
        if not stills_run:
            raise FileNotFoundError(f"shot {shot.id} uses from_asset={shot.from_asset!r}: pass --stills-run")
        return prepare_still(still_from_run(stills_run, shot.from_asset).read_bytes(), brief.aspect_ratio)
    return None


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "video"


def run_video(brief: VideoBrief, provider: VideoProvider, out_root, max_cost: float, qa=None,
              store: Optional[JobStore] = None, stills_run=None, max_attempts: int = 2, retries: int = 3,
              poll_interval: float = 5.0, poll_timeout: float = 900.0, webhook_url: Optional[str] = None,
              keep_audio: bool = False, ai_label: bool = True, do_stitch: bool = True,
              allow_partial: bool = False, resubmit_unknown: bool = False, run_id: Optional[str] = None,
              base_seed: Optional[int] = None, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic) -> dict:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    ffmpeg.require_ffmpeg()
    qa = qa or SkipVideoQA()
    run_id = run_id or datetime.now().strftime("video-%Y%m%d-%H%M%S")
    run_dir = Path(out_root) / run_id
    raw_dir, final_dir, frames_dir = run_dir / "raw", run_dir / "final", run_dir / "frames"
    for d in (raw_dir, final_dir / "clips", frames_dir):
        d.mkdir(parents=True, exist_ok=True)
    store = store or JobStore(Path(out_root) / "video-jobs.json")
    ledger = Ledger(max_cost)
    takes_negative = bool(getattr(getattr(provider, "spec", None), "negative_prompt", False))

    manifest = {
        "run_id": run_id, "tool_version": __version__, "kind": "video", "title": brief.title,
        "started_at": _now(), "finished_at": None, "status": "running", "stop_reason": None,
        "brief": {"source": brief.source, "brand_name": brief.brand_name, "aspect_ratio": brief.aspect_ratio,
                  "resolution": brief.resolution, "style": brief.style, "negative_prompt": brief.negative_prompt,
                  "characters": [c.__dict__ for c in brief.characters]},
        "provider": provider.name, "model": provider.model, "qa_model": getattr(qa, "model", None),
        "settings": {"max_cost_usd": max_cost, "max_attempts": max_attempts, "poll_timeout_s": poll_timeout,
                     "keep_audio": keep_audio, "ai_label": ai_label, "webhook": bool(webhook_url)},
        "totals": {}, "shots": [], "outputs": {},
    }
    writer = ManifestWriter(run_dir / "manifest.json", manifest)

    def update_totals():
        shots = manifest["shots"]
        attempts = [a for s in shots for a in s["attempts"]]
        manifest["totals"] = {
            "shots": len(shots),
            "accepted": sum(1 for s in shots if s["status"] == "accepted"),
            "failed": sum(1 for s in shots if s["status"] == "failed"),
            "timed_out": sum(1 for s in shots if s["status"] == "timed_out"),
            "not_run": sum(1 for s in shots if s["status"] == "not_run"),
            "submitted_jobs": sum(1 for a in attempts if a.get("job_id") and not a.get("reused")),
            "reused_clips": sum(1 for a in attempts if a.get("reused")),
            "provider_cost_usd": round(ledger.provider, 6), "qa_cost_usd": round(ledger.qa, 6),
            "total_cost_usd": round(ledger.total, 6),
        }
        writer.write()

    def finish(status: str, reason: Optional[str] = None) -> dict:
        manifest.update(status=status, stop_reason=reason, finished_at=_now())
        update_totals()
        return manifest

    for shot in brief.shots:
        manifest["shots"].append({"shot_id": shot.id, "status": "not_run", "duration_asked": shot.duration,
                                  "caption": shot.caption, "mode": None, "attempts": [], "clip": None})
    update_totals()

    ctx = _Ctx(brief, provider, qa, store, ledger, manifest, run_dir, raw_dir, final_dir, frames_dir, stills_run,
               max_attempts, retries, poll_interval, poll_timeout, webhook_url, keep_audio, ai_label,
               resubmit_unknown, base_seed, sleep, clock, takes_negative, update_totals)
    try:
        for idx, shot in enumerate(brief.shots):
            stop = _run_shot(idx, shot, ctx)
            if stop:
                return finish(*stop)
        accepted = [s for s in manifest["shots"] if s["status"] == "accepted"]
        complete = len(accepted) == len(manifest["shots"])
        if accepted and do_stitch and (complete or allow_partial):
            _assemble(brief, provider, manifest, run_dir, final_dir, accepted, keep_audio, ai_label)
    except Exception as e:  # never leave a manifest saying "running"; the CLI still alerts
        log.exception("video run crashed")
        return finish("crashed", f"{type(e).__name__}: {e}")
    waiting = [s for s in manifest["shots"] if s["status"] in RESUMABLE]
    if waiting:
        return finish("incomplete", f"{len(waiting)} shot(s) waiting ({', '.join(s['status'] for s in waiting)}); "
                                    "re-run the same command to resume without paying again")
    if not accepted:
        return finish("failed", "no clip passed")
    return finish("completed" if complete else "partial")


RESUMABLE = ("timed_out", "pending", "needs_review")


class _Ctx:
    def __init__(self, brief, provider, qa, store, ledger, manifest, run_dir, raw_dir, final_dir, frames_dir,
                 stills_run, max_attempts, retries, poll_interval, poll_timeout, webhook_url, keep_audio, ai_label,
                 resubmit_unknown, base_seed, sleep, clock, takes_negative, update_totals):
        self.__dict__.update(locals())
        del self.__dict__["self"]


def _run_shot(idx: int, shot: Shot, c: _Ctx) -> Optional[tuple]:
    """Make one shot. Returns (status, reason) when the whole run must stop, else None."""
    brief, provider, qa, store, ledger = c.brief, c.provider, c.qa, c.store, c.ledger
    entry = c.manifest["shots"][idx]
    entry["status"] = "in_progress"
    try:
        start_image = resolve_start_image(brief, shot, c.stills_run)
    except (OSError, ValueError) as e:
        entry.update(status="failed", failure_reason=f"start image: {e}")
        c.update_totals()
        return None
    entry["mode"] = "image-to-video" if start_image else "text-to-video"
    feedback = ""
    for attempt in range(1, c.max_attempts + 1):
        prompt = prompt_with_avoid(build_shot_prompt(brief, shot, feedback), brief.negative_prompt, c.takes_negative)
        seed = shot.seed
        if seed is None and c.base_seed is not None:
            seed = c.base_seed + idx * 1000 + attempt
        req = VideoRequest(prompt=prompt, aspect_ratio=brief.aspect_ratio, duration_seconds=shot.duration,
                           resolution=brief.resolution, seed=seed, negative_prompt=brief.negative_prompt,
                           start_image=start_image, generate_audio=brief.generate_audio,
                           shot_id=shot.id, attempt=attempt)
        key = req.fingerprint(provider.name, provider.model)
        rec = {"attempt": attempt, "started_at": _now(), "prompt": prompt, "fingerprint": key, "seed": seed,
               "job_id": None, "polls": 0, "cost_usd": 0.0, "qa": None, "qa_cost_usd": 0.0,
               "verification": None, "accepted": False, "reused": False, "error": None}
        entry["attempts"].append(rec)
        try:
            provider.check_request(req)
        except ValueError as e:
            rec["error"] = f"request not possible: {e}"
            entry.update(status="failed", failure_reason=rec["error"])
            c.update_totals()
            return None

        prior = store.get(key) or {}
        # An earlier run already paid for this exact request and it was rejected or failed:
        # never buy it again; move on to the next attempt with the feedback saved then.
        if prior.get("status") in (REJECTED, JOB_FAILED):
            feedback = prior.get("feedback") or "the previous clip was rejected; try a simpler, steadier shot"
            rec.update(skipped=True, error=f"skipped: this exact request was {prior['status']} in an earlier run")
            c.update_totals()
            continue

        reserved = 0.0
        reuse = store.reusable_file(key)
        if reuse is not None:  # 1. a verified clip for this exact request exists: free
            rec.update(reused=True, job_id=prior.get("job_id"), raw_file=str(reuse))
            raw_path, job_cost = reuse, 0.0
        else:
            # 2. Submit (or resume). The estimate is RESERVED against the cap the moment a job exists,
            #    so jobs that time out or fail to download still count.
            try:
                if prior.get("status") == UNKNOWN and not c.resubmit_unknown:
                    raise NeedsDecision(
                        f"shot {shot.id} attempt {attempt}: an earlier submit got no clear answer, so the provider "
                        "may have queued (and will bill) it. Check the provider dashboard, then re-run with "
                        "--resubmit-unknown to submit again.")
                if prior.get("status") == SUBMITTED and prior.get("job_id"):
                    job_id = prior["job_id"]
                    if hasattr(provider, "remember") and prior.get("endpoint"):
                        provider.remember(job_id, prior["endpoint"])
                    reserved = float(prior.get("estimate_usd") or provider.estimate_cost(req))
                    rec.update(job_id=job_id, resumed=True)
                else:
                    if kill_switch_on():
                        rec["error"] = f"{KILL_SWITCH_ENV} is set"
                        entry["status"] = "not_run"
                        return ("disabled", f"{KILL_SWITCH_ENV} is set: no paid jobs are submitted")
                    estimate = provider.estimate_cost(req)
                    rec["estimated_cost_usd"] = round(estimate + qa.estimate_cost(), 6)
                    ledger.require(estimate + qa.estimate_cost(), f"{shot.id} attempt {attempt}")
                    job_id = submit_once(provider, req, c.webhook_url, store, key, c.retries, c.sleep, estimate)
                    reserved = estimate
                    rec["job_id"] = job_id
                ledger.provider += reserved
                rec.update(cost_usd=round(reserved, 6), cost_is_estimate=True)
                c.update_totals()
            except CostCapReached as e:
                rec["error"] = str(e)
                entry["status"] = "not_run" if attempt == 1 else "failed"
                return ("stopped_cost_cap", str(e))
            except NeedsDecision as e:
                rec["error"] = str(e)
                entry["status"] = "not_run"
                return ("needs_decision", str(e))
            except (AuthenticationError, InsufficientFundsError) as e:
                rec.update(error=f"{type(e).__name__}: {e}", http_status=e.status_code)
                entry["status"] = "failed"
                return ("aborted_provider", f"{type(e).__name__} (HTTP {e.status_code}): {e}")
            except ProviderError as e:  # the provider refused the submit: no job, nothing billed
                rec.update(error=f"submit refused: {e}", http_status=e.status_code)
                feedback = "the provider refused the last request; keep the scene simple and brand-safe"
                c.update_totals()
                continue

            # 3. Wait. Any error from here on leaves the job "submitted": never a second paid job for it.
            try:
                job = wait_for(provider, job_id, c.poll_interval, c.poll_timeout, c.sleep, c.clock, rec,
                               c.update_totals)
            except PollTimeout as e:
                rec["error"] = str(e)
                entry.update(status="timed_out", failure_reason=str(e))
                c.update_totals()
                return None
            except ProviderError as e:
                rec.update(error=f"status check failed: {e}", http_status=e.status_code)
                entry.update(status="pending", failure_reason=rec["error"] + "; the job is kept, a re-run resumes it")
                c.update_totals()
                return None
            if job.status == FAILED:  # the provider says the job failed: not billed
                ledger.provider -= reserved
                fb = "the provider rejected or failed the last attempt; keep the scene simple and brand-safe"
                store.put(key, status=JOB_FAILED, error=job.error, feedback=fb)
                rec.update(error=f"job failed at the provider: {job.error}", cost_usd=0.0, cost_is_estimate=False)
                feedback = fb
                c.update_totals()
                continue
            try:
                data = call_with_retries(lambda _j=job: provider.download(_j), retries=c.retries, sleep=c.sleep)
            except ProviderError as e:
                rec["error"] = f"download failed: {e}"
                entry.update(status="pending", failure_reason=rec["error"] + "; the job is kept, a re-run downloads it")
                c.update_totals()
                return None
            raw_path = c.raw_dir / f"{shot.id}_a{attempt}.mp4"
            raw_path.write_bytes(data)
            rec["raw_file"] = str(raw_path.relative_to(c.run_dir))
            job_cost = None

        try:
            result = _check_and_finish(idx, shot, c, entry, rec, req, key, raw_path, job_cost, reserved, prompt)
        except CostCapReached as e:
            rec["error"] = str(e)
            entry["status"] = "failed"
            return ("stopped_cost_cap", str(e))
        except Exception as e:  # ffmpeg, disk, the QA call...: record it on this shot, keep going
            log.exception("shot %s attempt %d: processing failed", shot.id, attempt)
            rec["error"] = f"processing failed: {type(e).__name__}: {e}"
            entry.update(status="failed", failure_reason=rec["error"])
            c.update_totals()
            return None
        if result == "accepted" or result == "needs_review":
            return None
        feedback = result
    if entry["status"] == "in_progress":
        entry["status"] = "failed"
        entry.setdefault("failure_reason", f"no attempt passed in {c.max_attempts} tries")
        c.update_totals()
    return None


def _check_and_finish(idx, shot, c, entry, rec, req, key, raw_path, job_cost, reserved, prompt) -> str:
    """Verify, review and (if good) label one downloaded clip. Returns "accepted", "needs_review",
    or the feedback text for the next attempt."""
    brief, provider, qa, store, ledger = c.brief, c.provider, c.qa, c.store, c.ledger
    # Machine checks: free and fast, before any paid review. Stills are cropped to the brief's
    # shape first, so image-to-video is held to the same shape.
    v = ffmpeg.verify_clip(raw_path, shot.duration, brief.aspect_ratio)
    rec["verification"] = v.to_dict()
    measured = (v.probe or {}).get("duration")
    if job_cost is None:
        job_cost = provider.actual_cost(req, measured)
        ledger.provider += job_cost - reserved  # replace the reservation with the real cost
    rec.update(cost_usd=round(job_cost, 6), cost_is_estimate=False)
    if not v.ok:
        fb = "; ".join(v.problems)
        store.put(key, status=REJECTED, file=str(raw_path), problems=v.problems, feedback=fb)
        rec["error"] = "verification failed: " + fb
        c.update_totals()
        return fb
    store.put(key, status=DONE, file=str(Path(raw_path).resolve()), cost_usd=job_cost)

    frames = ffmpeg.extract_frames(raw_path, c.frames_dir / f"{shot.id}_a{req.attempt}")
    rec["frames"] = [str(f.relative_to(c.run_dir)) for f in frames]
    ledger.require(qa.estimate_cost(), f"QA of {shot.id} attempt {req.attempt}")
    verdict = qa.review([f.read_bytes() for f in frames], shot.prompt, brief.brand_name)
    ledger.qa += verdict.cost_usd
    rec.update(qa=verdict.to_dict(), qa_cost_usd=verdict.cost_usd, accepted=verdict.passed)
    if verdict.error:
        # The REVIEW failed (refusal, cut off, unreadable), not the clip: keep the paid clip
        # (still "done" in the job store, so a re-run reuses it free and reviews it again).
        rec["error"] = f"review not usable: {verdict.error}"
        entry.update(status="needs_review", failure_reason=rec["error"])
        c.update_totals()
        return "needs_review"
    if not verdict.passed:
        fb = verdict.feedback() or "the reviewer rejected the clip"
        store.put(key, status=REJECTED, feedback=fb)
        rec["feedback_for_next_attempt"] = fb
        c.update_totals()
        return fb

    clip = c.final_dir / "clips" / f"{idx + 1:02d}_{shot.id}.mp4"
    meta = label_metadata(provider.name, provider.model, f"{brief.title} - {shot.id}") if c.ai_label else {}
    ffmpeg.write_metadata(raw_path, clip, meta, keep_audio=c.keep_audio)
    if c.ai_label:
        sidecar(clip, provider.name, provider.model, [prompt], f"{brief.title} - {shot.id}")
    entry.update(status="accepted", clip=str(clip.relative_to(c.run_dir)), accepted_attempt=req.attempt,
                 duration_measured=measured)
    c.update_totals()
    return "accepted"


def submit_once(provider, req, webhook_url, store: JobStore, key: str, retries: int, sleep, estimate: float) -> str:
    """Submit, retrying ONLY when the provider clearly did not take the job (HTTP 429: rate limited).

    A network error, a timeout (408) or a gateway error (5xx) can arrive AFTER the provider queued
    the job, and video APIs have no idempotency key, so a retry could pay twice. Those are recorded
    as UNKNOWN and the run stops for a decision.
    """
    endpoint = provider.endpoint_for(req) if hasattr(provider, "endpoint_for") else None
    for n in range(retries + 1):
        try:
            job_id = provider.submit(req, webhook_url=webhook_url)
            store.put(key, status=SUBMITTED, job_id=job_id, endpoint=endpoint, shot=req.shot_id,
                      attempt=req.attempt, provider=provider.name, model=provider.model, estimate_usd=estimate)
            return job_id
        except ProviderError as e:
            code = e.status_code
            if code == 429 and n < retries:
                sleep(min(30.0, 2.0 * (2 ** n)))
                continue
            if code is None or code == 408 or code >= 500:
                store.put(key, status=UNKNOWN, error=str(e), shot=req.shot_id, attempt=req.attempt)
                raise NeedsDecision(f"submit for shot {req.shot_id} got no clear answer ({e}); the provider may "
                                    "have queued it. Check the dashboard, then re-run with --resubmit-unknown.") from e
            raise
    raise AssertionError("unreachable")


def wait_for(provider, job_id, interval, timeout, sleep, clock, rec, on_poll):
    deadline = clock() + timeout
    transient = 0
    while True:
        try:
            job = provider.poll(job_id)
            transient = 0
        except ProviderError as e:
            if not e.retryable or transient >= 5:
                raise
            transient += 1
            job = None
        rec["polls"] += 1
        if job is not None:
            rec["last_status"] = job.status
            if job.queue_position is not None:
                rec["queue_position"] = job.queue_position
            if job.status in (SUCCEEDED, FAILED):
                return job
        on_poll()
        if clock() >= deadline:
            raise PollTimeout(f"job {job_id} not finished after {timeout:.0f}s (last status "
                              f"{rec.get('last_status')}); it is still recorded and a re-run resumes it")
        sleep(interval)


def _assemble(brief, provider, manifest, run_dir, final_dir, accepted, keep_audio, ai_label):
    clips = [run_dir / s["clip"] for s in accepted]
    name = slugify(brief.title)
    out = final_dir / f"{name}.mp4"
    meta = label_metadata(provider.name, provider.model, brief.title) if ai_label else {"title": brief.title}
    ffmpeg.stitch(clips, out, brief.aspect_ratio, short_side=720, keep_audio=keep_audio, metadata=meta)
    manifest["outputs"]["video"] = str(out.relative_to(run_dir))
    if ai_label:
        prompts = [a["prompt"] for s in accepted for a in s["attempts"] if a.get("accepted")]
        side = sidecar(out, provider.name, provider.model, prompts, brief.title,
                       extra={"clips": [Path(c).name for c in clips], "audio": "kept" if keep_audio else "none"})
        manifest["outputs"]["ai_label"] = str(side.relative_to(run_dir))
        (final_dir / f"{name}.disclosure.txt").write_text(DISCLOSURE + "\n", encoding="utf-8")
        manifest["outputs"]["disclosure_text"] = str((final_dir / f"{name}.disclosure.txt").relative_to(run_dir))
    items = [(s.get("caption"), ffmpeg.probe(run_dir / s["clip"]).duration) for s in accepted]
    srt = write_srt(items, final_dir / f"{name}.srt")
    if srt:
        manifest["outputs"]["subtitles"] = str(srt.relative_to(run_dir))
    p = ffmpeg.probe(out)
    manifest["outputs"]["video_probe"] = p.to_dict()
