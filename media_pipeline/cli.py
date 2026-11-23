"""Command line.

Images: `media-pipeline run brief.yaml --provider mock --max-cost 0.50`
Video:  `media-pipeline video estimate|plan|run video-brief.yaml ...`
Avatar: `media-pipeline avatar --image face.png --text "Hello" --i-have-consent --max-cost 1.00`
Music:  `media-pipeline music --prompt "warm lo-fi piano" --seconds 15 --max-cost 0.05`
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import yaml

from .avatar import ConsentError, make_avatar
from .brief import BriefError, load_brief
from .lipsync import lipsync_report
from .music import make_music
from .pipeline import run_pipeline
from .providers import IdeogramProvider, MockProvider
from .providers.avatar import AVATAR_MODELS, DEFAULT_AVATAR_MODEL, AvatarRequest, FalAvatarProvider, MockAvatarProvider
from .providers.base import AuthenticationError
from .providers.fal_video import DEFAULT_MODEL as FAL_DEFAULT_MODEL
from .providers.fal_video import MODELS as FAL_MODELS
from .providers.fal_video import FalVideoProvider
from .providers.mock_video import MockVideoProvider
from .providers.music import DEFAULT_MUSIC_MODEL, MUSIC_MODELS, FalMusicProvider, MockMusicProvider, MusicRequest
from .qa import DEFAULT_MODEL, ClaudeQA, QAParseError, SkipQA
from .report import make_contact_sheet
from .secrets import get_secret
from .video.alerts import notify
from .video.brief import brief_to_dict, load_video_brief
from .video.cost import estimate_brief, format_estimate
from .video.ffmpeg import FFmpegError
from .video.qa import VIDEO_QA_ESTIMATE_USD, ClaudeVideoQA, SkipVideoQA
from .video.report import make_video_contact_sheet
from .video.runner import run_video
from .video.shotlist import DEFAULT_PLANNER_MODEL, ClaudeShotPlanner, apply_plan, simple_plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="media-pipeline", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="generate every asset in a brief")
    r.add_argument("brief", help="brief file (.yaml, .yml or .json)")
    r.add_argument("--provider", choices=["mock", "ideogram"], default="mock")
    r.add_argument("--max-cost", type=float, required=True, help="hard cap in USD for the whole run (images + QA)")
    r.add_argument("--max-attempts", type=int, default=3, help="generations per image before it is marked failed")
    r.add_argument("--retries", type=int, default=3, help="retries per call on rate limits / 5xx")
    r.add_argument("--out", default="out", help="output folder (a sub-folder is made per run)")
    r.add_argument("--run-id", default=None)
    r.add_argument("--seed", type=int, default=1000, help="base seed (each attempt gets its own seed)")
    r.add_argument("--no-qa", action="store_true", help="skip Claude QA and accept every image")
    r.add_argument("--qa-model", default=DEFAULT_MODEL)
    r.add_argument("--min-score", type=int, default=7, help="lowest QA score (1-10) that can pass")
    r.add_argument("--png", action="store_true", help="also export PNG next to each WebP")
    r.add_argument("--no-ai-label", dest="ai_label", action="store_false",
                   help="do not write the 'AI-generated' metadata label into final files (on by default)")
    r.add_argument("--speed", choices=["turbo", "default", "quality"], default="turbo",
                   help="Ideogram rendering speed (turbo is cheapest)")
    r.add_argument("--inject-defect", action="append", default=[], metavar="ASSET:DEFECT[@ATTEMPT]",
                   help="mock only: garbled_text, extra_fingers, off_brand_colours, missing_text or fail:N")
    r.add_argument("--mock-cost", type=float, default=0.0, help="mock only: simulated USD per image")
    r.add_argument("--contact-sheet", action="store_true", help="write contact_sheet.png for the run")
    r.add_argument("-v", "--verbose", action="store_true")

    c = sub.add_parser("contact-sheet", help="make a contact sheet PNG from a finished run folder")
    c.add_argument("run_dir")
    c.add_argument("--out", default=None)
    c.add_argument("--title", default=None)

    v = sub.add_parser("video", help="AI video: plan, estimate, run")
    vsub = v.add_subparsers(dest="video_command", required=True)

    def provider_args(a):
        a.add_argument("--provider", choices=["mock", "fal"], default="mock")
        a.add_argument("--model", default=FAL_DEFAULT_MODEL, help=f"fal model: {', '.join(FAL_MODELS)}")
        a.add_argument("--mock-cost", type=float, default=0.0, help="mock only: simulated USD per second")

    ve = vsub.add_parser("estimate", help="price every shot of a video brief before spending anything")
    ve.add_argument("brief")
    provider_args(ve)
    ve.add_argument("--max-attempts", type=int, default=2)
    ve.add_argument("--qa", action="store_true", help="include the Claude frame review in the estimate")

    vp = vsub.add_parser("plan", help="turn a brief's story into a shot list (Claude, or --offline)")
    vp.add_argument("brief")
    vp.add_argument("--out", required=True, help="where to write the planned brief (.yaml)")
    vp.add_argument("--offline", action="store_true", help="no Claude: one shot per sentence")
    vp.add_argument("--planner-model", default=DEFAULT_PLANNER_MODEL)
    vp.add_argument("--min-shot", type=float, default=2.0)
    vp.add_argument("--max-shot", type=float, default=10.0)
    vp.add_argument("--target", type=float, default=None, help="total seconds (default: the brief's target)")

    vr = vsub.add_parser("run", help="make every shot, verify, label, stitch, subtitle")
    vr.add_argument("brief")
    provider_args(vr)
    vr.add_argument("--max-cost", type=float, required=True, help="hard cap in USD (clips + QA)")
    vr.add_argument("--max-attempts", type=int, default=2)
    vr.add_argument("--retries", type=int, default=3)
    vr.add_argument("--out", default="out")
    vr.add_argument("--run-id", default=None)
    vr.add_argument("--seed", type=int, default=None, help="base seed (default: the provider picks)")
    vr.add_argument("--stills-run", default=None, help="image run folder whose accepted stills shots can use")
    vr.add_argument("--qa", action="store_true", help="Claude reviews sampled frames of every clip")
    vr.add_argument("--qa-model", default=DEFAULT_MODEL)
    vr.add_argument("--min-score", type=int, default=7)
    vr.add_argument("--poll-interval", type=float, default=5.0)
    vr.add_argument("--poll-timeout", type=float, default=900.0)
    vr.add_argument("--webhook-url", default=None, help="fal calls this when a job ends (optional)")
    vr.add_argument("--keep-audio", action="store_true", help="keep the model's own sound (default: none)")
    vr.add_argument("--no-ai-label", dest="ai_label", action="store_false")
    vr.add_argument("--no-stitch", dest="stitch", action="store_false")
    vr.add_argument("--allow-partial", action="store_true", help="stitch even if some shots failed")
    vr.add_argument("--resubmit-unknown", action="store_true",
                    help="resubmit a job whose earlier submit got no answer (may pay twice)")
    vr.add_argument("--inject-video-defect", action="append", default=[], metavar="SHOT:DEFECT[@ATTEMPT]",
                    help="mock only: black, frozen, short, wrong_shape, fail, stuck, lost")
    vr.add_argument("--contact-sheet", action="store_true")
    vr.add_argument("-v", "--verbose", action="store_true")

    a = sub.add_parser("avatar", help="talking avatar: portrait + speech -> lip-synced clip")
    a.add_argument("--image", required=True, help="portrait (PNG/JPEG): synthetic, or one you have rights to")
    speech = a.add_mutually_exclusive_group(required=True)
    speech.add_argument("--text", help="what the avatar says (read by a TTS voice)")
    speech.add_argument("--audio", help="your own voice-over file (MP3/WAV)")
    a.add_argument("--voice", default="af_heart", help="TTS voice (Kokoro: af_heart, am_adam, ...)")
    a.add_argument("--prompt", default=None, help="optional direction for the performance")
    a.add_argument("--resolution", choices=["720p", "1080p"], default="720p")
    a.add_argument("--turbo", action="store_true", help="faster, slightly lower quality (OmniHuman v1.5)")
    a.add_argument("--provider", choices=["mock", "fal"], default="mock")
    a.add_argument("--model", default=DEFAULT_AVATAR_MODEL, help=f"fal model: {', '.join(AVATAR_MODELS)}")
    a.add_argument("--max-cost", type=float, required=True, help="hard cap in USD (TTS + animation + QA)")
    a.add_argument("--i-have-consent", dest="consent", action="store_true",
                   help="you confirm the right to use this face and voice (required)")
    a.add_argument("--estimate-only", action="store_true", help="print the worst-case price and stop")
    a.add_argument("--qa", action="store_true", help="Claude reviews sampled frames")
    a.add_argument("--qa-model", default=DEFAULT_MODEL)
    a.add_argument("--title", default="Talking avatar")
    a.add_argument("--out", default="out")
    a.add_argument("--run-id", default=None)
    a.add_argument("--no-ai-label", dest="ai_label", action="store_false")
    a.add_argument("--loudness", type=float, default=None, metavar="LUFS",
                   help="normalise the audio to this loudness, e.g. -14 for social platforms")
    a.add_argument("--mock-defect", default=None, help="mock only: no_audio, short, tts_fail, fail")
    a.add_argument("-v", "--verbose", action="store_true")

    ls = sub.add_parser("lipsync", help="screen a talking-head clip: does the mouth follow the voice?")
    ls.add_argument("video")
    ls.add_argument("--mouth", required=True, metavar="X,Y,W,H", help="mouth box in pixels (look at one frame)")
    ls.add_argument("--json", default=None, help="also write the report here")

    mu = sub.add_parser("music", help="AI music: text prompt -> short clip")
    mu.add_argument("--prompt", required=True)
    mu.add_argument("--seconds", type=float, required=True)
    mu.add_argument("--vocals", dest="instrumental", action="store_false", help="allow vocals (default: instrumental)")
    mu.add_argument("--seed", type=int, default=None)
    mu.add_argument("--provider", choices=["mock", "fal"], default="mock")
    mu.add_argument("--model", default=DEFAULT_MUSIC_MODEL, help=f"fal model: {', '.join(MUSIC_MODELS)}")
    mu.add_argument("--max-cost", type=float, required=True, help="hard cap in USD for this call")
    mu.add_argument("--estimate-only", action="store_true")
    mu.add_argument("--title", default="AI music clip")
    mu.add_argument("--out", default="out")
    mu.add_argument("--run-id", default=None)
    mu.add_argument("--no-ai-label", dest="ai_label", action="store_false")
    mu.add_argument("--loudness", type=float, default=None, metavar="LUFS",
                   help="normalise the audio to this loudness, e.g. -14 for social platforms")
    mu.add_argument("--mock-defect", default=None, help="mock only: short, silent, clipped, fail")
    mu.add_argument("-v", "--verbose", action="store_true")
    return p


def _report(m: dict, main_output: str) -> int:
    run_dir = Path(m["_out"]) / m["run_id"]
    t = m["totals"]
    print(f"{m['kind']} run {m['run_id']}: {m['status']}" + (f" ({m['stop_reason']})" if m["stop_reason"] else ""))
    print(f"  cost: ${t['total_cost_usd']:.4f} (cap ${m['max_cost_usd']:.2f})")
    if main_output in m["outputs"]:
        print(f"  {main_output}: {run_dir / m['outputs'][main_output]}")
        print(f"  disclosure to post with it: {m['disclosure_text']}")
    print(f"  manifest: {run_dir / 'manifest.json'}")
    sent = notify(m)
    if sent["alert"]:
        print("  failure alert sent to ALERT_WEBHOOK_URL")
    return 0 if m["status"] == "completed" else 1


def avatar_main(args) -> int:
    image = Path(args.image)
    if not image.is_file():
        print(f"error: no image at {image}", file=sys.stderr)
        return 2
    mime = {".png": "image/png", ".webp": "image/webp"}.get(image.suffix.lower(), "image/jpeg")
    try:
        req = AvatarRequest(image=image.read_bytes(), image_mime=mime, text=args.text,
                            audio=Path(args.audio).read_bytes() if args.audio else None,
                            audio_mime="audio/wav" if (args.audio or "").lower().endswith(".wav") else "audio/mpeg",
                            voice=args.voice, resolution=args.resolution, prompt=args.prompt, turbo=args.turbo)
        if args.provider == "mock":
            provider = MockAvatarProvider(defect=args.mock_defect)
        else:
            if args.mock_defect:
                raise ValueError("--mock-defect only works with --provider mock")
            provider = FalAvatarProvider(get_secret("FAL_KEY") or "", model=args.model)
    except (AuthenticationError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.estimate_only:
        est = provider.estimate_cost(req) if req.text is not None else None
        if est is None:
            print("estimate: give --text, or run with the audio (the price is per second of audio)")
        else:
            print(f"estimate: ${est:.4f} worst case ({provider.model}, ~{len(req.text.split())} words)")
        return 0
    qa = None
    if args.qa:
        if not get_secret("ANTHROPIC_API_KEY"):
            print("error: set ANTHROPIC_API_KEY (or drop --qa)", file=sys.stderr)
            return 2
        qa = ClaudeVideoQA(model=args.qa_model)
    try:
        m = make_avatar(req, provider, args.out, max_cost=args.max_cost, consent=args.consent, title=args.title,
                        qa=qa, run_id=args.run_id, ai_label=args.ai_label, loudness=args.loudness)
    except ConsentError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    m["_out"] = args.out
    return _report(m, "video")


def music_main(args) -> int:
    req = MusicRequest(prompt=args.prompt, seconds=args.seconds, instrumental=args.instrumental, seed=args.seed)
    try:
        if args.provider == "mock":
            provider = MockMusicProvider(defect=args.mock_defect)
        else:
            if args.mock_defect:
                raise ValueError("--mock-defect only works with --provider mock")
            provider = FalMusicProvider(get_secret("FAL_KEY") or "", model=args.model)
        if args.estimate_only:
            print(f"estimate: ${provider.estimate_cost(req):.4f} worst case ({provider.model}, {args.seconds:g}s)")
            return 0
    except (AuthenticationError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    m = make_music(req, provider, args.out, max_cost=args.max_cost, title=args.title, run_id=args.run_id,
                   ai_label=args.ai_label, loudness=args.loudness)
    m["_out"] = args.out
    return _report(m, "audio")


def make_video_provider(args, colours=None):
    if args.provider == "mock":
        return MockVideoProvider(cost_per_second=args.mock_cost, polls_to_finish=2,
                                 defects=getattr(args, "inject_video_defect", []), colours=colours)
    if getattr(args, "inject_video_defect", None):
        raise ValueError("--inject-video-defect only works with --provider mock")
    return FalVideoProvider(get_secret("FAL_KEY") or "", model=args.model)


def video_main(args) -> int:
    try:
        brief = load_video_brief(args.brief, allow_no_shots=(args.video_command == "plan"))
    except BriefError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.video_command == "plan":
        if not brief.story:
            print("error: the brief has no story to plan from", file=sys.stderr)
            return 2
        if args.offline:
            plan = simple_plan(brief, args.min_shot, args.max_shot, args.target)
        else:
            if not get_secret("ANTHROPIC_API_KEY"):
                print("error: set ANTHROPIC_API_KEY (or use --offline)", file=sys.stderr)
                return 2
            try:
                plan = ClaudeShotPlanner(model=args.planner_model).plan(brief, args.min_shot, args.max_shot,
                                                                         args.target)
            except QAParseError as e:
                print(f"error: the plan could not be used: {e}", file=sys.stderr)
                return 1
        planned = apply_plan(brief, plan)
        out = Path(args.out)
        out.write_text(yaml.safe_dump(brief_to_dict(planned), sort_keys=False, allow_unicode=True), encoding="utf-8")
        (out.with_suffix(".plan.json")).write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"{len(plan['shots'])} shots, {plan['total_seconds']:g}s -> {out}")
        for n in plan.get("notes", []):
            print(f"  note: {n}")
        if plan.get("cost_usd"):
            print(f"  planning cost: ${plan['cost_usd']:.4f}")
        return 0

    try:
        provider = make_video_provider(args, brief.brand_colours)
    except (AuthenticationError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.video_command == "estimate":
        est = estimate_brief(brief, provider, qa_estimate=VIDEO_QA_ESTIMATE_USD if args.qa else 0.0,
                             max_attempts=args.max_attempts)
        print(format_estimate(est))
        return 2 if est["errors"] else 0

    if args.qa:
        if not get_secret("ANTHROPIC_API_KEY"):
            print("error: set ANTHROPIC_API_KEY (or drop --qa)", file=sys.stderr)
            return 2
        qa = ClaudeVideoQA(model=args.qa_model, min_score=args.min_score)
    else:
        qa = SkipVideoQA()
    try:
        m = run_video(brief, provider, args.out, max_cost=args.max_cost, qa=qa, stills_run=args.stills_run,
                      max_attempts=args.max_attempts, retries=args.retries, poll_interval=args.poll_interval,
                      poll_timeout=args.poll_timeout, webhook_url=args.webhook_url, keep_audio=args.keep_audio,
                      ai_label=args.ai_label, do_stitch=args.stitch, allow_partial=args.allow_partial,
                      resubmit_unknown=args.resubmit_unknown, run_id=args.run_id, base_seed=args.seed)
    except FFmpegError as e:
        print(f"error: {e}", file=sys.stderr)
        notify({"run_id": args.run_id, "title": brief.title, "status": "crashed", "stop_reason": str(e), "totals": {}})
        return 2
    run_dir = Path(args.out) / m["run_id"]
    t = m["totals"]
    print(f"\nVideo run {m['run_id']}: {m['status']}" + (f" ({m['stop_reason']})" if m["stop_reason"] else ""))
    for s in m["shots"]:
        print(f"  {s['shot_id']:<24} {s['status']:<10} {s.get('mode') or '':<15} attempts {len(s['attempts'])}")
    print(f"  cost: clips ${t['provider_cost_usd']:.4f} + QA ${t['qa_cost_usd']:.4f} = ${t['total_cost_usd']:.4f}"
          f" (cap ${args.max_cost:.2f}); reused {t['reused_clips']} clip(s)")
    for k, val in m["outputs"].items():
        if k != "video_probe":
            print(f"  {k}: {run_dir / val}")
    print(f"  manifest: {run_dir / 'manifest.json'}")
    if args.contact_sheet and any(a.get("frames") for s in m["shots"] for a in s["attempts"]):
        print(f"  contact sheet: {make_video_contact_sheet(run_dir)}")
    sent = notify(m)
    if sent["alert"]:
        print("  failure alert sent to ALERT_WEBHOOK_URL")
    return 0 if m["status"] == "completed" else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "anthropic", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.command == "video":
        return video_main(args)
    if args.command == "avatar":
        return avatar_main(args)
    if args.command == "music":
        return music_main(args)
    if args.command == "lipsync":
        try:
            box = tuple(int(v) for v in args.mouth.split(","))
            if len(box) != 4:
                raise ValueError
        except ValueError:
            print("error: --mouth takes X,Y,W,H", file=sys.stderr)
            return 2
        rep = lipsync_report(args.video, box)
        if args.json:
            Path(args.json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"lip sync {'PASS' if rep['ok'] else 'CHECK BY EYE'}: correlation {rep['best_correlation']}, "
              f"mouth leads the voice by {rep['mouth_leads_voice_ms']} ms ({rep['rule']})")
        return 0 if rep["ok"] else 1

    if args.command == "contact-sheet":
        print(make_contact_sheet(args.run_dir, args.out, args.title))
        return 0

    try:
        brief = load_brief(args.brief)
    except BriefError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.provider == "mock":
        provider = MockProvider(cost_per_image=args.mock_cost, defects=args.inject_defect)
    else:
        if args.inject_defect:
            print("error: --inject-defect only works with --provider mock", file=sys.stderr)
            return 2
        try:
            provider = IdeogramProvider(get_secret("IDEOGRAM_API_KEY") or "", rendering_speed=args.speed)
        except AuthenticationError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if args.no_qa:
        qa = SkipQA()
    else:
        if not get_secret("ANTHROPIC_API_KEY"):
            print("error: set ANTHROPIC_API_KEY (or use --no-qa)", file=sys.stderr)
            return 2
        qa = ClaudeQA(model=args.qa_model, min_score=args.min_score)

    manifest = run_pipeline(brief, provider, qa, args.out, max_cost=args.max_cost,
                            max_attempts=args.max_attempts, retries=args.retries,
                            base_seed=args.seed, run_id=args.run_id, also_png=args.png,
                            ai_label=args.ai_label)
    run_dir = f"{args.out}/{manifest['run_id']}"
    t = manifest["totals"]
    print(f"\nRun {manifest['run_id']}: {manifest['status']}")
    if manifest["stop_reason"]:
        print(f"  reason: {manifest['stop_reason']}")
    for e in manifest["assets"]:
        tries = len(e["attempts"])
        print(f"  {e['asset_id']:<16} v{e['variant']}  {e['status']:<10} attempts {tries}"
              + (f"  alt: {e['alt_text']}" if e.get("alt_text") else ""))
    print(f"  cost: images ${t['provider_cost_usd']:.4f} + QA ${t['qa_cost_usd']:.4f} = "
          f"${t['total_cost_usd']:.4f} (cap ${args.max_cost:.2f})")
    print(f"  manifest: {run_dir}/manifest.json")
    if args.contact_sheet:
        print(f"  contact sheet: {make_contact_sheet(run_dir)}")
    return 0 if manifest["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
