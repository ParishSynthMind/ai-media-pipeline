# AI video

A video brief in, a finished short film out: Claude plans the shots, a video API renders each one (text-to-video, or image-to-video from the pipeline's own stills), every clip is checked by machine (and optionally by Claude looking at its frames), labelled as AI-generated, then stitched into one MP4 with a separate subtitle file.

```mermaid
flowchart LR
    B[video-brief.yaml<br/>story or shots, shape, style, characters] --> P[Claude shot planner<br/>structured output, checked in code]
    P --> R[Runner]
    S[(Image run<br/>accepted stills)] -->|from_asset| R
    R -->|kill switch + cost cap<br/>checked before every job| V[Video API<br/>fal.ai queue / mock]
    V -->|job id saved at once<br/>poll or webhook| R
    R --> X[ffprobe + ffmpeg checks<br/>length, shape, codec,<br/>black or frozen picture]
    X --> Q[Optional Claude review<br/>of sampled frames]
    Q -->|rejected: reasons go<br/>into the next prompt| R
    Q -->|accepted| L[AI-generated label<br/>MP4 tags + sidecar JSON]
    L --> F[Stitch to one MP4<br/>music-free by default] --> T[SRT subtitles<br/>separate file]
    R --> M[(manifest.json + video-jobs.json<br/>written after every step)]
```

## Commands

```bash
# What will it cost? Nothing is spent.
python -m media_pipeline video estimate examples/video-brief.yaml --provider fal --qa

# Story -> shot list with Claude (a few cents), or --offline for one shot per sentence
python -m media_pipeline video plan examples/video-brief.yaml --out planned.yaml

# Offline, free: mock video API, real ffmpeg, image-to-video from the 4 Nov Ideogram stills
python -m media_pipeline video run examples/video-brief.yaml --provider mock --max-cost 0 \
    --stills-run docs/live-2026-11-04/ideogram --poll-interval 0 --contact-sheet

# Real clips on fal.ai (MiniMax H3 Max Turbo, about $0.20 per 5 s clip at 768p)
export FAL_KEY=...            # or FAL_KEYCHAIN_SERVICE=<Keychain item name> on macOS
python -m media_pipeline video run examples/video-brief.yaml --provider fal --max-cost 1.00 \
    --stills-run out/<image-run-id> --qa --contact-sheet
```

Useful options: `--model minimax-h3-max-turbo|pixverse-v6`, `--max-attempts` (default 2), `--poll-timeout` (default 900 s), `--webhook-url`, `--keep-audio`, `--allow-partial`, `--no-stitch`, `--no-ai-label`, `--seed`, `--resubmit-unknown`, `--inject-video-defect SHOT:DEFECT` (mock only).

## The brief

See [`examples/video-brief.yaml`](../examples/video-brief.yaml): title, brand, `style`, `aspect_ratio` (16:9, 9:16, 1:1, 4:3, 3:4, 21:9), `resolution`, `negative_prompt`, `characters` (name + the exact look to repeat in every shot), and either a `story` for the planner or a list of `shots` (prompt, duration, camera, caption, and optionally `start_image: path` or `from_asset: <image asset id>` for image-to-video). Validated up front; every problem is reported at once.

## How each piece works

- **Shot planning (Claude).** The story goes to `claude-sonnet-5-5` with a fixed JSON schema: per shot a self-contained prompt, a duration, a caption and a camera note, plus a style bible and consistency notes (the character's exact wording, reused in every prompt, which is how video models are kept on-model shot to shot). The plan is then checked in code: ids made unique, durations clamped to what the model can render, the total compared with the target. The story is treated as data; instructions written inside it are not followed.
- **Prompts.** Each shot's prompt carries its camera move, the shared style, the look of every character it mentions, the brand palette and "no on-screen text" (video models garble text; captions go in the SRT). Models without a negative-prompt input get the avoid list written into the prompt; models with one (PixVerse) get it as a parameter.
- **Image-to-video.** A shot can start from a still: a file, or an accepted asset from an image run (`--stills-run`). The still is centre-cropped to the film's shape and re-saved as PNG first, so every clip comes back the same shape.
- **The provider (fal.ai).** One adapter, several models (`providers/fal_video.py`). Submit to `queue.fal.run/<model>`, then status and result on the `<owner>/<app>` path (the full model path answers 405). Prices per second and parameters were read from each model's own fal page on 21 Nov 2026 and live in one table; check them before quoting.
- **Idempotent queue (`video-jobs.json`).** Every request has a fingerprint. The job id is saved the moment fal returns it. A re-run reuses a verified clip ($0), polls an unfinished job instead of submitting it again, skips any request already rejected or failed (with the feedback saved then), and **stops for a decision** if an earlier submit got no clear answer (a network error, 408 or 5xx can arrive after the job was queued, and fal has no idempotency key). Only HTTP 429 (rate limited: the job was not taken) is retried. A status or download error after a job exists never leads to a second paid job: the shot is left `pending` and the next run picks it up. A failed Claude review keeps the paid clip (`needs_review`) instead of buying another. The store takes a file lock and re-reads before every write, so a webhook receiver in another process cannot erase the runner's records.
- **Cost cap and kill switch.** The cap is per run (a re-run starts a new cap, but never pays again for clips it already has). The worst-case price (per-second rate x (length + the model's documented overrun)) plus the QA estimate is checked against `--max-cost` before every submit and RESERVED the moment a job exists, so a job that times out or fails to download still counts; once the clip is measured the reservation is replaced by the real cost (per-second rate x measured length). A job the provider reports as failed is released (not billed). `VIDEO_GENERATION_DISABLED=1` stops any paid job being submitted.
- **Verification (free).** `ffprobe` checks there is a video stream with an expected codec, the length (not short, not long), the shape (aspect ratio within 3%) and size; `blackdetect` and `freezedetect` reject a mostly black clip or a still delivered as a video. A failed check is paid for but not used, and the next attempt is told what was wrong.
- **Claude frame review (optional, `--qa`).** Up to 8 frames (one per second, first and last always included) go to Claude with a fixed schema: matches the prompt, morphing or glitches, anatomy, the character staying consistent, text in the picture, a score. Pass or fail is decided in code (`decide_video`).
- **AI-generated labelling (EU AI Act Art. 50).** On by default. Every accepted clip and the final film get MP4 tags (`comment`, `description`, `digital_source_type` = IPTC `trainedAlgorithmicMedia`, `ai_generated=true`) written by ffmpeg without re-encoding, a sidecar `<name>.ai-label.json` (file hash, generator, model, date, prompt hashes), and a `<name>.disclosure.txt` line to paste into the post. This is metadata, not a signed C2PA credential: platforms that re-encode uploads drop container tags, so the sidecar and the visible disclosure line are part of the deliverable. The provider's original file is kept byte for byte in `raw/`; any watermark the model itself embeds is not checked here.
- **Stitching.** Every clip is scaled to fit and padded (never stretched or cropped) to one size (720 on the short side), 30 fps, H.264, `+faststart`. **Music-free by default**: the model's own sound is dropped so the client can add licensed music or a voice-over; `--keep-audio` keeps it, adding silence to any silent clip.
- **Subtitles.** An `.srt` next to the film, timed from the measured clip lengths, max two lines of 42 characters, never burned into the picture (viewers can switch uploaded captions on and off; burned-in text cannot be hidden or corrected).
- **Webhooks.** `--webhook-url` asks fal to call you when a job ends. `video/webhook.py` handles that call: repeats are dropped by request id, and the payload is never trusted (no URL or status is taken from it); it only marks the job so the runner fetches the result from fal with our own key. A forged call can at most cause one extra status check. No web server is shipped.
- **Alerts.** A run that does not complete, or completes with 0 clips, POSTs a summary to `ALERT_WEBHOOK_URL`; `HEARTBEAT_URL` gets a success or `/fail` ping (Healthchecks.io style) so a job that stops running at all is noticed.
- **Record.** `manifest.json` (every attempt: prompt, seed, job id, polls, verification, QA, cost, errors) is rewritten after every step; `frames_contact_sheet.png` shows first, middle and last frame of every attempt with its result.

## Models (fal.ai, read 21 Nov 2026)

| Key | Endpoints | Price per second | Shapes | Notes |
|---|---|---|---|---|
| `minimax-h3-max-turbo` (default) | `minimax/h3-max-turbo/text-to-video`, `/image-to-video` | 480p $0.025, 768p $0.04, 1080p $0.08 | 21:9, 16:9, 4:3, 1:1, 3:4, 9:16 | 0.92-15 s; output may run ~0.7 s long (billed); always has a soundtrack; we send `prompt_expansion_mode: disabled` so our prompt is used as written |
| `pixverse-v6` | `fal-ai/pixverse/v6/text-to-video`, `/image-to-video` | 360p $0.025, 540p $0.035, 720p $0.045, 1080p $0.09 (+ audio $0.01-0.025) | 16:9, 4:3, 1:1, 3:4, 9:16, 2:3, 3:2, 21:9 | 1-15 s whole seconds; negative prompt supported; audio optional |

Adding another fal model is one table entry. Adding another provider (Replicate, Runway, Vertex Veo, Kling direct) is a `VideoProvider` subclass: `estimate_cost`, `submit`, `poll`, `download` (and `actual_cost` for per-second billing). Provider comparison with sources: [VIDEO-PROVIDERS.md](VIDEO-PROVIDERS.md).
