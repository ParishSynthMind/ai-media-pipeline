"""Talking avatar: portrait + speech -> lip-synced clip, with a hard cost cap, checks and AI labels.

Order of work, each paid step guarded by the cap:
1. consent: refuse to run unless the operator confirms they have the right to use the face and
   the voice (a synthetic face or one they own / have written permission for);
2. price the whole job worst case (TTS + animation of the estimated speech) and refuse if over;
3. TTS (if text was given), then re-price with the REAL speech length and refuse if now over;
4. animate; then machine checks (real video, has the speech, length matches the audio, not
   frozen or black, audio level sane) and an optional Claude frame review (face consistent,
   no glitches or extra fingers);
5. label: MP4 metadata + sidecar JSON saying it is synthetic, plus the disclosure line to post.
The manifest records every step, cost and check, so a run can be audited afterwards.
"""
from __future__ import annotations

import json
import logging
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .audio import check_audio, loudness_lufs, normalize_loudness, probe_audio, sniff_audio_ext
from .providers.avatar import AvatarProvider, AvatarRequest, Speech, estimate_speech_seconds
from .providers.base import ProviderError
from .video.ffmpeg import FFmpegError, extract_frames, verify_clip, write_metadata
from .video.label import IPTC_AI_SOURCE, sidecar

log = logging.getLogger(__name__)

AVATAR_DISCLOSURE = ("This video was made with AI: a synthetic talking avatar with an AI-generated voice. "
                     "The person shown is not a real person speaking.")
SYNC_TOLERANCE_SECONDS = 0.5  # video length vs speech length


class ConsentError(ValueError):
    pass


def avatar_qa_prompt(request: AvatarRequest) -> str:
    said = f' saying: "{request.text}"' if request.text else ""
    return ("A single person in a head-and-shoulders portrait talks to camera" + said + ". The mouth moves with "
            "speech, the face, hair and clothes stay the same person in every frame, no extra fingers or "
            "hands, no warping. " + (request.prompt or ""))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_avatar(request: AvatarRequest, provider: AvatarProvider, out_dir, max_cost: float, consent: bool,
                title: str = "Talking avatar", qa=None, brand_name: str = "", run_id: Optional[str] = None,
                ai_label: bool = True, loudness: Optional[float] = None) -> dict:
    if not consent:
        raise ConsentError("refusing to run: confirm you have the right to use this face and voice "
                           "(--i-have-consent). Never use a real person's likeness without their written OK.")
    run_id = run_id or datetime.now().strftime("avatar-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    m = {"run_id": run_id, "kind": "avatar", "title": title, "provider": provider.name, "model": provider.model,
         "tts_model": provider.tts_model if request.text is not None else None,
         "licence": getattr(provider, "licence", ""), "started_at": _now(), "max_cost_usd": max_cost,
         "consent_confirmed": True, "resolution": request.resolution, "text": request.text, "voice":
         request.voice if request.text is not None else None, "status": "running", "stop_reason": None,
         "steps": [], "outputs": {}, "checks": {},
         "totals": {"shots": 1, "accepted": 0, "provider_cost_usd": 0.0, "qa_cost_usd": 0.0, "total_cost_usd": 0.0}}
    image_ext = "." + request.image_mime.split("/")[-1].replace("jpeg", "jpg")
    (run_dir / ("source_image" + image_ext)).write_bytes(request.image)

    def spend(usd: float) -> None:
        t = m["totals"]
        t["provider_cost_usd"] = round(t["provider_cost_usd"] + usd, 6)
        t["total_cost_usd"] = round(t["provider_cost_usd"] + t["qa_cost_usd"], 6)

    def finish(status: str, reason: Optional[str] = None) -> dict:
        m["status"], m["stop_reason"], m["finished_at"] = status, reason, _now()
        (run_dir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        return m

    qa_budget = qa.estimate_cost() if qa is not None else 0.0
    try:
        # 1. price before paying anything
        if request.audio is not None:
            with tempfile.NamedTemporaryFile(suffix=sniff_audio_ext(request.audio)) as f:
                f.write(request.audio)
                f.flush()
                audio_seconds = probe_audio(f.name).duration
            known = True
        else:
            audio_seconds, known = estimate_speech_seconds(request.text), False
        limit = provider.max_audio_seconds(request)
        if audio_seconds > limit:
            return finish("refused", f"speech {'is' if known else 'would be about'} {audio_seconds:.1f}s; "
                                     f"{provider.model} at {request.resolution} takes under {limit:g}s")
        estimate = provider.estimate_cost(request, audio_seconds if known else None) + qa_budget
        m["estimate_usd"] = round(estimate, 6)
        if estimate > max_cost:
            return finish("refused", f"worst case ${estimate:.4f} is over the cap ${max_cost:.2f}; nothing was paid")

        # 2. speech
        if request.audio is not None:
            speech = Speech(request.audio, 0.0)
        else:
            speech = provider.speak(request)
            spend(speech.cost_usd)
            m["steps"].append({"step": "tts", "job_id": speech.job_id, "cost_usd": speech.cost_usd})
        speech_path = run_dir / ("speech" + sniff_audio_ext(speech.audio))
        speech_path.write_bytes(speech.audio)
        audio_seconds = probe_audio(speech_path).duration
        m["outputs"]["speech"] = speech_path.name
        m["speech_seconds"] = audio_seconds
        m["checks"]["speech"] = check_audio(speech_path, max_silent_fraction=0.6).to_dict()
        if audio_seconds > limit:
            return finish("refused", f"the speech is {audio_seconds:.1f}s; {provider.model} takes under {limit:g}s")
        exact = m["totals"]["provider_cost_usd"] + provider.animate_cost(audio_seconds, request) + qa_budget
        m["estimate_after_tts_usd"] = round(exact, 6)
        if exact > max_cost:
            return finish("refused", f"with the real speech length ({audio_seconds:.2f}s) the job is ${exact:.4f}, "
                                     f"over the cap ${max_cost:.2f}; only the TTS was paid")

        # 3. animate
        result = provider.animate(request, speech, audio_seconds)
        spend(result.cost_usd)
        m["steps"].append({"step": "animate", "job_id": result.job_id, "cost_usd": result.cost_usd,
                           "billed_seconds": result.billed_seconds})
    except ProviderError as e:
        log.error("avatar run failed: %s", e)
        return finish("failed", str(e))
    except FFmpegError as e:
        return finish("failed", f"could not read the audio: {e}")

    raw = run_dir / "avatar_raw.mp4"
    raw.write_bytes(result.video)
    if loudness is not None:  # e.g. -14 LUFS for social platforms; checks then run on what will be posted
        try:
            m["loudness_before_lufs"] = loudness_lufs(raw)
            raw.replace(run_dir / "avatar_model.mp4")
            normalize_loudness(run_dir / "avatar_model.mp4", raw, loudness)
            m["loudness_after_lufs"] = loudness_lufs(raw)
        except FFmpegError as e:
            log.warning("loudness step skipped: %s", e)

    # 4. checks
    v = verify_clip(raw, audio_seconds, None, duration_tolerance=SYNC_TOLERANCE_SECONDS)
    problems = list(v.problems)
    probe_d = v.probe or {}
    if probe_d and not probe_d.get("has_audio"):
        problems.append("the clip has no audio track (the speech is missing)")
    elif probe_d:
        drift = abs(probe_d["duration"] - audio_seconds)
        if drift > SYNC_TOLERANCE_SECONDS:
            problems.append(f"clip is {probe_d['duration']:.2f}s but the speech is {audio_seconds:.2f}s")
        a = check_audio(raw, max_silent_fraction=0.6)
        m["checks"]["clip_audio"] = a.to_dict()
        problems += [f"clip audio: {p}" for p in a.problems]
    m["checks"]["video"] = v.to_dict()
    frames = []
    if probe_d:
        frames = extract_frames(raw, run_dir / "frames", every_seconds=1.0)
        m["outputs"]["frames"] = [str(f.relative_to(run_dir)) for f in frames]
    if qa is not None and frames and not problems:
        verdict = qa.review([f.read_bytes() for f in frames], avatar_qa_prompt(request), brand_name or title)
        m["totals"]["qa_cost_usd"] = round(verdict.cost_usd, 6)
        spend(0.0)
        m["checks"]["qa"] = verdict.to_dict()
        if not verdict.passed:
            problems.append("frame review: " + ("; ".join(verdict.reasons) or f"score {verdict.score}"))
    m["checks"]["problems"] = problems

    # 5. label
    final = run_dir / "avatar.mp4"
    if ai_label:
        write_metadata(raw, final, {"title": title, "comment": f"AI-generated talking avatar ({provider.name} "
                                    f"{provider.model}, voice {m['tts_model'] or 'supplied'})",
                                    "description": AVATAR_DISCLOSURE, "digital_source_type": IPTC_AI_SOURCE,
                                    "ai_generated": "true"}, keep_audio=True)
        side = sidecar(final, provider.name, provider.model, [request.text or request.prompt or ""], title,
                       extra={"disclosure_text": AVATAR_DISCLOSURE, "kind": "synthetic talking avatar",
                              "voice": "AI-generated (" + m["tts_model"] + ")" if m["tts_model"] else "supplied audio",
                              "consent_confirmed": True})
        m["outputs"]["label"] = side.name
    else:
        final.write_bytes(raw.read_bytes())
    m["outputs"]["video"] = final.name
    m["disclosure_text"] = AVATAR_DISCLOSURE
    if problems:
        return finish("failed_checks", "; ".join(problems))
    m["totals"]["accepted"] = 1
    return finish("completed")
