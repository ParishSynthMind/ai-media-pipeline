"""The video brief: what film to make, in which shape, from which shots.

Either list the shots yourself, or give a `story` and let Claude plan the shot
list (`media-pipeline video plan`). Validated up front, every problem at once,
before any money is spent.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from ..brief import HEX_RE, ID_RE, BriefError
from ..providers.video import ASPECT_RATIOS

RESOLUTIONS = ("360p", "480p", "540p", "720p", "768p", "1080p")
MAX_SHOTS = 24
MAX_PROMPT_CHARS = 1500
MAX_CAPTION_CHARS = 120
SAFE_PATH_RE = re.compile(r"^[^\x00]+$")


@dataclass
class Character:
    name: str
    description: str


@dataclass
class Shot:
    id: str
    prompt: str
    duration: float = 5.0
    caption: Optional[str] = None  # subtitle text for this shot (goes in the SRT, never burned in)
    camera: Optional[str] = None
    start_image: Optional[str] = None  # path to a still, for image-to-video
    from_asset: Optional[str] = None  # an accepted asset id from an image run (--stills-run)
    seed: Optional[int] = None


@dataclass
class VideoBrief:
    title: str
    brand_name: str
    brand_colours: List[str]
    style: str
    aspect_ratio: str
    resolution: str
    shots: List[Shot]
    characters: List[Character] = field(default_factory=list)
    negative_prompt: Optional[str] = None
    story: Optional[str] = None
    target_seconds: Optional[float] = None
    generate_audio: bool = False
    source: Optional[str] = None
    base_dir: Optional[Path] = None

    @property
    def total_seconds(self) -> float:
        return round(sum(s.duration for s in self.shots), 3)


def _num(v, where, problems, lo=0.5, hi=60.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        problems.append(f"{where} must be a number of seconds")
        return 5.0
    if not (lo <= f <= hi):
        problems.append(f"{where} must be between {lo} and {hi} seconds")
    return f


def parse_shots(raw, problems: List[str], allow_empty: bool) -> List[Shot]:
    if raw in (None, []) and allow_empty:
        return []
    if not isinstance(raw, list) or not raw:
        problems.append("shots must be a non-empty list (or give a story and run `video plan`)")
        return []
    if len(raw) > MAX_SHOTS:
        problems.append(f"at most {MAX_SHOTS} shots per brief")
    shots, seen = [], set()
    for i, s in enumerate(raw):
        where = f"shots[{i}]"
        if not isinstance(s, dict):
            problems.append(f"{where} must be a mapping")
            continue
        sid = str(s.get("id") or f"shot-{i + 1}").strip()
        if not ID_RE.match(sid):
            problems.append(f"{where}.id {sid!r} must be lowercase letters, digits, - or _")
        elif sid in seen:
            problems.append(f"{where}.id {sid!r} is used twice")
        seen.add(sid)
        prompt = str(s.get("prompt") or "").strip()
        if not prompt:
            problems.append(f"{where}.prompt is required")
        if len(prompt) > MAX_PROMPT_CHARS:
            problems.append(f"{where}.prompt is over {MAX_PROMPT_CHARS} characters")
        duration = _num(s.get("duration", 5), f"{where}.duration", problems, 1.0, 15.0)
        caption = s.get("caption")
        caption = str(caption).strip() if caption not in (None, "") else None
        if caption and len(caption) > MAX_CAPTION_CHARS:
            problems.append(f"{where}.caption is over {MAX_CAPTION_CHARS} characters (subtitles must be readable)")
        if s.get("start_image") and s.get("from_asset"):
            problems.append(f"{where}: give start_image OR from_asset, not both")
        seed = s.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            problems.append(f"{where}.seed must be a whole number")
            seed = None
        shots.append(Shot(id=sid, prompt=prompt, duration=duration, caption=caption,
                          camera=(str(s["camera"]).strip() if s.get("camera") else None),
                          start_image=(str(s["start_image"]) if s.get("start_image") else None),
                          from_asset=(str(s["from_asset"]) if s.get("from_asset") else None), seed=seed))
    return shots


def video_brief_from_dict(data: dict, source: Optional[str] = None, base_dir: Optional[Path] = None,
                          allow_no_shots: bool = False) -> VideoBrief:
    if not isinstance(data, dict):
        raise BriefError("the video brief must be a mapping at the top level")
    problems: List[str] = []
    title = str(data.get("title") or "").strip()
    if not title:
        problems.append("title is required")
    brand = data.get("brand") or {}
    if not isinstance(brand, dict):
        problems.append("brand must be a mapping")
        brand = {}
    name = str(brand.get("name") or "").strip()
    if not name:
        problems.append("brand.name is required")
    colours = []
    for c in brand.get("colours") or brand.get("colors") or []:
        if HEX_RE.match(str(c).strip()):
            colours.append(str(c).strip().upper())
        else:
            problems.append(f"brand colour {c!r} is not a 6-digit hex colour")
    style = str(data.get("style") or brand.get("style_notes") or "").strip()
    aspect = str(data.get("aspect_ratio") or "16:9").strip()
    if aspect not in ASPECT_RATIOS:
        problems.append(f"aspect_ratio {aspect!r} must be one of {', '.join(ASPECT_RATIOS)}")
    res = str(data.get("resolution") or "768p").strip().lower()
    if res not in RESOLUTIONS:
        problems.append(f"resolution {res!r} must be one of {', '.join(RESOLUTIONS)}")
    chars = []
    for i, c in enumerate(data.get("characters") or []):
        if not isinstance(c, dict) or not c.get("name") or not c.get("description"):
            problems.append(f"characters[{i}] needs a name and a description")
            continue
        chars.append(Character(str(c["name"]).strip(), str(c["description"]).strip()))
    story = str(data["story"]).strip() if data.get("story") else None
    target = data.get("target_seconds")
    target = _num(target, "target_seconds", problems, 2.0, 180.0) if target is not None else None
    shots = parse_shots(data.get("shots"), problems, allow_empty=allow_no_shots or bool(story))
    if not shots and not story:
        problems.append("give shots, or a story for `video plan` to turn into shots")
    audio = data.get("generate_audio", False)
    if not isinstance(audio, bool):
        problems.append("generate_audio must be true or false")
        audio = False
    if problems:
        raise BriefError("video brief has problems:\n- " + "\n- ".join(problems))
    neg = data.get("negative_prompt")
    return VideoBrief(title=title, brand_name=name, brand_colours=colours, style=style, aspect_ratio=aspect,
                      resolution=res, shots=shots, characters=chars, negative_prompt=(str(neg) if neg else None),
                      story=story, target_seconds=target, generate_audio=audio, source=source, base_dir=base_dir)


def load_video_brief(path, allow_no_shots: bool = False) -> VideoBrief:
    path = Path(path)
    if not path.exists():
        raise BriefError(f"video brief not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as e:
        raise BriefError(f"could not read {path.name}: {e}") from e
    return video_brief_from_dict(data, source=str(path), base_dir=path.parent.resolve(),
                                 allow_no_shots=allow_no_shots)


def brief_to_dict(b: VideoBrief) -> dict:
    """The brief as plain data (used to write a planned brief back to YAML)."""
    out = {"title": b.title, "brand": {"name": b.brand_name, "colours": b.brand_colours},
           "style": b.style, "aspect_ratio": b.aspect_ratio, "resolution": b.resolution,
           "generate_audio": b.generate_audio}
    if b.characters:
        out["characters"] = [{"name": c.name, "description": c.description} for c in b.characters]
    if b.negative_prompt:
        out["negative_prompt"] = b.negative_prompt
    if b.story:
        out["story"] = b.story
    if b.target_seconds:
        out["target_seconds"] = b.target_seconds
    out["shots"] = []
    for s in b.shots:
        d = {"id": s.id, "prompt": s.prompt, "duration": s.duration}
        for k in ("caption", "camera", "start_image", "from_asset", "seed"):
            if getattr(s, k) is not None:
                d[k] = getattr(s, k)
        out["shots"].append(d)
    return out
