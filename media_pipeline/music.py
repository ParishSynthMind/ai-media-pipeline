"""AI music: text prompt -> short music clip, with a hard cost cap, audio checks and AI labels.

1. price the call worst case and refuse if it is over the cap (nothing is paid);
2. generate one clip;
3. check it: a real audio file, the asked length (within 1 s or 10 %), not nearly silent,
   not peaking at full scale (clipped), not mostly silence;
4. label it: container tags + a sidecar JSON saying it is AI-generated, with the model's
   licence terms as read from its page, and the disclosure line to post.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .audio import check_audio, loudness_lufs, normalize_loudness, sniff_audio_ext, write_audio_metadata
from .providers.base import ProviderError
from .providers.music import MusicProvider, MusicRequest
from .video.ffmpeg import FFmpegError
from .video.label import IPTC_AI_SOURCE, sidecar

log = logging.getLogger(__name__)

MUSIC_DISCLOSURE = "This music was made with AI (generative music model)."


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_music(request: MusicRequest, provider: MusicProvider, out_dir, max_cost: float,
               title: str = "AI music clip", run_id: Optional[str] = None, ai_label: bool = True,
               loudness: Optional[float] = None) -> dict:
    run_id = run_id or datetime.now().strftime("music-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    m = {"run_id": run_id, "kind": "music", "title": title, "provider": provider.name, "model": provider.model,
         "licence": provider.licence, "prompt": request.prompt, "seconds": request.seconds,
         "instrumental": request.instrumental, "started_at": _now(), "max_cost_usd": max_cost,
         "status": "running", "stop_reason": None, "outputs": {}, "checks": {},
         "totals": {"shots": 1, "accepted": 0, "provider_cost_usd": 0.0, "qa_cost_usd": 0.0, "total_cost_usd": 0.0}}

    def finish(status: str, reason: Optional[str] = None) -> dict:
        m["status"], m["stop_reason"], m["finished_at"] = status, reason, _now()
        (run_dir / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
        return m

    try:
        estimate = provider.estimate_cost(request)
    except ValueError as e:
        return finish("refused", str(e))
    m["estimate_usd"] = estimate
    if estimate > max_cost:
        return finish("refused", f"worst case ${estimate:.4f} is over the cap ${max_cost:.2f}; nothing was paid")
    try:
        result = provider.generate(request)
    except ProviderError as e:
        log.error("music run failed: %s", e)
        return finish("failed", str(e))
    m["totals"]["provider_cost_usd"] = m["totals"]["total_cost_usd"] = round(result.cost_usd, 6)
    m["job_id"], m["provider_meta"] = result.job_id, result.meta

    ext = sniff_audio_ext(result.audio)
    raw = run_dir / ("music_raw" + ext)
    raw.write_bytes(result.audio)
    if loudness is not None:
        try:
            m["loudness_before_lufs"] = loudness_lufs(raw)
            raw.replace(run_dir / ("music_model" + ext))
            normalize_loudness(run_dir / ("music_model" + ext), raw, loudness)
            m["loudness_after_lufs"] = loudness_lufs(raw)
        except FFmpegError as e:
            log.warning("loudness step skipped: %s", e)
    tolerance = max(1.0, 0.1 * request.seconds)
    check = check_audio(raw, request.seconds, tolerance=tolerance)
    m["checks"]["audio"] = check.to_dict()

    final = run_dir / ("music" + ext)
    if ai_label:
        try:
            write_audio_metadata(raw, final, {"title": title, "comment": f"AI-generated music ({provider.name} "
                                              f"{provider.model})", "description": MUSIC_DISCLOSURE,
                                              "digital_source_type": IPTC_AI_SOURCE, "ai_generated": "true"})
        except FFmpegError as e:  # a container that will not take tags: keep the audio; the sidecar labels it
            log.warning("could not tag %s: %s", raw.name, e)
            final.write_bytes(raw.read_bytes())
        side = sidecar(final, provider.name, provider.model, [request.prompt], title,
                       extra={"disclosure_text": MUSIC_DISCLOSURE, "kind": "AI-generated music",
                              "licence": provider.licence})
        m["outputs"]["label"] = side.name
    else:
        final.write_bytes(raw.read_bytes())
    m["outputs"]["audio"] = final.name
    m["disclosure_text"] = MUSIC_DISCLOSURE
    if not check.ok:
        return finish("failed_checks", "; ".join(check.problems))
    m["totals"]["accepted"] = 1
    return finish("completed")
