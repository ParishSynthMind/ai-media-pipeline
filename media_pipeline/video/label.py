"""AI-generated labelling for video (EU AI Act Article 50(2): machine-readable marking).

Two marks, both on by default:
1. Container metadata in the MP4 itself (title, comment, description, and a
   `digital_source_type` tag holding the IPTC term trainedAlgorithmicMedia),
   written by ffmpeg without re-encoding.
2. A sidecar JSON file next to the video (`<name>.ai-label.json`) with the same
   facts plus the generator, model, date, prompt hashes and the plain-language
   disclosure line to put in the post or caption.

This is plain metadata, not a signed C2PA content credential: a platform that
re-encodes uploads (most social platforms do) drops container tags, which is
why the sidecar and the visible disclosure line exist. Whether the video model
itself embeds a watermark (for example Google's SynthID in Veo) depends on the
vendor; it is recorded as `provider_marks` = "not checked" unless known.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from .ffmpeg import write_metadata

IPTC_AI_SOURCE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
DISCLOSURE = "This video was made with AI (generative video model)."


def label_metadata(generator: str, model: str, title: str) -> dict:
    return {
        "title": title,
        "comment": f"AI-generated video (made with {generator} {model})",
        "description": DISCLOSURE,
        "digital_source_type": IPTC_AI_SOURCE,
        "ai_generated": "true",
    }


def sidecar(video_path, generator: str, model: str, prompts: List[str], title: str,
            provider_marks: str = "not checked", extra: Optional[dict] = None) -> Path:
    video_path = Path(video_path)
    data = {
        "ai_generated": True,
        "digital_source_type": IPTC_AI_SOURCE,
        "disclosure_text": DISCLOSURE,
        "file": video_path.name,
        "sha256": hashlib.sha256(video_path.read_bytes()).hexdigest(),
        "title": title,
        "generator": generator,
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_sha256": [hashlib.sha256(p.encode()).hexdigest()[:16] for p in prompts],
        "provider_marks": provider_marks,
        "standard": "EU AI Act Article 50(2) machine-readable marking (metadata, not a signed C2PA credential)",
    }
    if extra:
        data.update(extra)
    out = video_path.with_name(video_path.stem + ".ai-label.json")
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out


def label_clip(src, dst, generator: str, model: str, title: str, prompts: List[str],
               provider_marks: str = "not checked", keep_audio: bool = False) -> dict:
    """Copy src to dst with the metadata label, then write the sidecar. Returns both paths."""
    write_metadata(src, dst, label_metadata(generator, model, title), keep_audio=keep_audio)
    side = sidecar(dst, generator, model, prompts, title, provider_marks)
    return {"video": Path(dst), "sidecar": side}
