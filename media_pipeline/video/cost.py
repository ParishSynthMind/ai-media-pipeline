"""Cost estimate for a whole video brief, before anything is paid for."""
from __future__ import annotations

from typing import Optional

from ..providers.video import VideoProvider, VideoRequest
from .brief import VideoBrief


def estimate_brief(brief: VideoBrief, provider: VideoProvider, qa_estimate: float = 0.0,
                   plan_estimate: float = 0.0, max_attempts: int = 1) -> dict:
    """Per-shot worst-case price (first attempt) and the total if every shot needs `max_attempts`."""
    rows, first = [], 0.0
    for shot in brief.shots:
        req = VideoRequest(prompt=shot.prompt, aspect_ratio=brief.aspect_ratio, duration_seconds=shot.duration,
                           resolution=brief.resolution, generate_audio=brief.generate_audio, shot_id=shot.id,
                           start_image=b"x" if (shot.start_image or shot.from_asset) else None)
        error: Optional[str] = None
        try:
            cost = provider.estimate_cost(req)
        except ValueError as e:
            cost, error = 0.0, str(e)
        rows.append({"shot": shot.id, "seconds": shot.duration,
                     "mode": "image-to-video" if req.is_image_to_video else "text-to-video",
                     "clip_usd": round(cost, 4), "qa_usd": round(qa_estimate, 4), "error": error})
        first += cost + qa_estimate
    worst = first * max(1, max_attempts) + plan_estimate
    return {"provider": provider.name, "model": provider.model, "resolution": brief.resolution,
            "seconds": brief.total_seconds, "shots": rows, "first_attempt_usd": round(first + plan_estimate, 4),
            "worst_case_usd": round(worst, 4), "max_attempts": max_attempts,
            "errors": [r["error"] for r in rows if r["error"]]}


def format_estimate(est: dict) -> str:
    lines = [f"Estimate: {est['provider']} {est['model']} at {est['resolution']}, {est['seconds']:g}s total"]
    for r in est["shots"]:
        lines.append(f"  {r['shot']:<24} {r['seconds']:>5.1f}s  {r['mode']:<15} clip ${r['clip_usd']:.4f}"
                     + (f"  QA ${r['qa_usd']:.4f}" if r["qa_usd"] else "")
                     + (f"  ERROR: {r['error']}" if r["error"] else ""))
    lines.append(f"  first attempt of every shot: ${est['first_attempt_usd']:.4f}")
    lines.append(f"  worst case ({est['max_attempts']} attempts each): ${est['worst_case_usd']:.4f}"
                 " -> set --max-cost at or above what you are willing to pay")
    return "\n".join(lines)
