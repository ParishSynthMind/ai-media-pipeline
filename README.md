# AI Media Pipeline

**Images and short AI videos for a brand, with a hard cost cap and checks a business can rely on.** Images are proven live (Ideogram + Claude QA). Video is built, tested offline against a mock video API with real ffmpeg, and **proven live on fal.ai with one real 5-second clip** (see Status).

Batch AI image generation that a business can actually rely on. A brief file lists the images a brand needs (prompt, required text, sizes). The pipeline generates each one through a pluggable image provider, has **Claude check every image** (does it match the prompt, is the text spelled right, are there extra fingers or limbs, are the brand colours there), regenerates rejected images with Claude's reasons fed back into the prompt, then resizes the keepers to every target size as WebP with an optional watermark and Claude-written alt text. A **hard cost cap** is checked before every paid call, and a `manifest.json` records every attempt, verdict and cent spent.

![Live run with Ideogram: three images generated, checked by Claude and accepted](media/contact-sheet-ideogram.png)

*A live run on 4 November 2026: Ideogram 3.0 made the three images from `examples/brief.yaml`, Claude passed each one, total cost $0.1055. Below, a run with deliberately broken images shows Claude rejecting them and the pipeline regenerating.*

![Claude rejecting garbled text, a malformed hand and off-brand colours](media/contact-sheet-qa-rejections.png)

## How it works

```mermaid
flowchart LR
    B[brief.yaml<br/>brand, colours, assets] --> P[Pipeline]
    P -->|cost cap checked<br/>before every call| G[Image provider<br/>Ideogram / mock / your own]
    G -->|retry 429 / 5xx<br/>with backoff| G
    G --> Q[Claude vision QA<br/>strict JSON verdict]
    Q -->|rejected: reasons go<br/>into the next prompt| P
    Q -->|accepted| X[Resize to every size<br/>WebP, watermark, alt text]
    P --> M[(manifest.json<br/>written after every attempt)]
    X --> M
```

1. **Brief.** YAML or JSON with the brand name, hex colours, style notes, an optional watermark, and a list of assets (prompt, exact text to show, one or more sizes, how many variants). It is validated up front and every problem is reported at once, so a typo fails in a second, not after money has been spent.
2. **Cost cap.** Before each generation the provider's price plus a QA estimate is checked against `--max-cost`; the cap is re-checked before every retry. If the next call would go over, the run stops cleanly and the manifest says why. For Ideogram the price comes from the API itself (a free `dry_run` quote), with a fallback table if the quote fails.
3. **Generate.** Rate limits, timeouts and 5xx are retried with exponential backoff and jitter. An empty wallet (402) or a bad key (401) stops the whole run immediately, because every later call would fail the same way.
4. **Claude QA.** Each image goes to `claude-sonnet-5-5` with the prompt, brand colours and required text. Claude returns a fixed JSON schema (structured output): matches prompt, garbled text, text it actually read, anatomy problems, brand colours present, a 1 to 10 score, reasons, and alt text. **Whether the image passes is decided in code** from those fields (`qa.decide`), so the rule is explicit and tested. An unreadable or refused review never approves an image.
5. **Regenerate.** A rejection turns into concrete instructions for the next attempt ("the text read RFESH RQAST; it must read exactly FRESH ROAST..."), up to `--max-attempts`. After that the image is marked failed and the run moves on.
6. **Post-process.** Accepted images are centre-cropped (never stretched) to every target size, saved as WebP (and PNG with `--png`), watermarked if the brief asks, and the alt text is stored.
7. **Record.** `manifest.json` is rewritten atomically after every attempt, so a crash or Ctrl-C leaves an accurate record of what was made and what it cost. `--contact-sheet` draws every attempt and verdict on one PNG.

## AI video (new, 21 Nov 2026)

A video brief in, a finished short film out. Full guide: [docs/VIDEO.md](docs/VIDEO.md).

- **Claude plans the shots** from a story (structured output: a prompt, duration, caption and camera move per shot, plus the character's exact look repeated in every prompt so it stays on-model), and the plan is checked in code.
- **fal.ai renders each shot** (one key reaches MiniMax, PixVerse, Kling, Seedance...; default MiniMax H3 Max Turbo, about $0.20 for a 5 s clip at 768p), text-to-video or **image-to-video from this pipeline's own accepted stills**.
- **An idempotent job queue:** the job id is saved the moment it exists, a re-run reuses finished clips for $0 and polls unfinished jobs instead of paying again, and an unanswered submit stops the run for a decision instead of risking a double charge. Webhooks are supported and never trusted (the result is always fetched with our own key).
- **Hard cost cap and kill switch** before every paid job; real cost from the measured clip length.
- **Every clip verified with ffprobe/ffmpeg** (length, shape, codec, mostly black, frozen), then optionally **reviewed by Claude from sampled frames** (morphing, anatomy, the character changing, text in the picture); rejections feed the next attempt.
- **Labelled as AI-generated** (EU AI Act Art. 50): MP4 metadata tags, a sidecar JSON and a disclosure line.
- **Stitched** into one MP4 (padded, never stretched; music-free by default) with **subtitles as a separate SRT**, never burned in.
- **Failure alert and heartbeat** URLs so a broken or empty run is never silent.

```bash
python -m media_pipeline video estimate examples/video-brief.yaml --provider fal --qa      # price first, $0
python -m media_pipeline video run examples/video-brief.yaml --provider mock --max-cost 0 \
    --stills-run docs/live-2026-11-04/ideogram --poll-interval 0 --contact-sheet         # offline, free
```

![Offline video run: one image-to-video shot from the real Ideogram still, two text-to-video shots from the mock API](media/video-mock-run-contact-sheet.png)

*Offline run with the mock video API (real ffmpeg, no keys): shot 1 starts from the real 4 November Ideogram still, shots 2 and 3 are the mock's moving test pattern. This shows the pipeline, not what a real video model draws.*

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# Offline, free: mock provider, no QA
python -m media_pipeline run examples/brief.yaml --provider mock --no-qa --max-cost 0 --contact-sheet

# Mock images with deliberate defects, checked by real Claude (a few cents)
export ANTHROPIC_API_KEY=...
python -m media_pipeline run examples/brief.yaml --provider mock --max-cost 0.30 \
    --inject-defect instagram-post:garbled_text --inject-defect web-banner:extra_fingers \
    --inject-defect story:off_brand_colours --contact-sheet

# Real images from Ideogram 3.0 (turbo is about $0.03 per image)
export IDEOGRAM_API_KEY=...
python -m media_pipeline run examples/brief.yaml --provider ideogram --speed turbo --max-cost 0.60 --contact-sheet
```

On macOS the keys can stay in the Keychain: set `ANTHROPIC_KEYCHAIN_SERVICE` / `IDEOGRAM_KEYCHAIN_SERVICE` to the item names and they are read at run time, never written to disk or logged.

Useful options: `--max-attempts` (default 3), `--retries` (default 3), `--min-score` (default 7), `--speed turbo|default|quality`, `--png`, `--seed`, `--run-id`, `--no-ai-label`.

### AI-generated content labelling (EU AI Act Article 50)

Article 50 asks for AI-generated images, audio and video to be marked in a machine-readable way, and for deepfake-style content to be disclosed to viewers. What applies here:

- **What this pipeline makes:** still images (Ideogram 3.0 live; a mock for tests) and short videos (fal.ai, one live clip on 22 Nov 2026, the rest mock-tested). Video gets its own label: MP4 tags (`comment`, `description`, `digital_source_type` = `trainedAlgorithmicMedia`, `ai_generated=true`), a sidecar `.ai-label.json` and a `.disclosure.txt` line; see [docs/VIDEO.md](docs/VIDEO.md). The film's audio is dropped by default, so no generated audio ships unless `--keep-audio` is used.
- **The pipeline's own label (on by default):** every final WebP and PNG gets XMP metadata with the IPTC Digital Source Type `trainedAlgorithmicMedia` (the standard term for generative-AI media) and a description "AI-generated image (made with <provider>)"; WebP also gets it in EXIF ImageDescription, PNG in text chunks (`AI-Generated: true`, `Comment`). The manifest records `settings.ai_label`. Turn it off with `--no-ai-label` only if the client has asked in writing. It is plain metadata, not a signed C2PA content credential: a re-save or a platform that strips metadata removes it.
- **Provider marks:** the original files in `raw/` are saved byte for byte as the provider sent them, so any metadata the provider embedded stays there. The final files are re-encoded (crop, resize, WebP), which drops provider metadata such as C2PA manifests; only the label above is carried. Whether Ideogram embeds C2PA content credentials or an invisible watermark, and whether it would survive resizing, is not checked in this repo: check Ideogram's current docs. SynthID is Google's watermark for its own models (Imagen, Gemini, Veo) and does not apply to Ideogram.
- **Visible marks:** the brief's optional `watermark` is a brand mark, not an AI disclosure. Where viewers must be told (realistic people or events), add a visible "AI-generated" note in the post or caption too.

Tested offline in `tests/test_ai_label.py` (labels read back from WebP and PNG, the switch, an end-to-end mock run); the November 2026 live outputs in `docs/` predate the label.

### Add a provider

For video, subclass `VideoProvider` (`providers/video.py`): `estimate_cost`, `submit`, `poll`, `download`; the fal adapter is the worked example.

For images, subclass `ImageProvider` (`media_pipeline/providers/base.py`): `estimate_cost(request)` must return the price **before** the call, and `generate(request)` returns the image bytes and the real cost, or raises one of the typed errors (`TransientProviderError` is retried, `AuthenticationError` and `InsufficientFundsError` stop the run, `ContentRejectedError` counts as a failed attempt). The Ideogram provider is about 180 lines and is the worked example.

## Tests

`pytest` runs 223 tests with no network and no keys (Ideogram and fal mocked with `responses`, Claude with a fake client, video files made for real by ffmpeg):

- **Brief:** both example files load, every validation error is reported together, sizes and colours are normalised, bad files fail cleanly.
- **Ideogram:** the exact multipart request (aspect ratio, seed, brand palette, negative prompt), image download, the `dry_run` quote and its cache, fallback pricing, every error mapping (401, 402, 422, 429, 5xx), an unsafe image still being costed, an expired download link, a 402 aborting the run cleanly.
- **QA:** the request shape (model, image, structured-output schema) and cost from token usage, tolerant JSON parsing, malformed replies, refusals and cut-off replies counted as rejections, the pass rule, the feedback text.
- **Pipeline:** the cost cap stopping before overspend (including across regenerations and at a $0 cap), rejection then regeneration with feedback, giving up after max attempts and moving on, a low score alone being a rejection, transient errors recovered, the manifest contents.
- **Post-processing:** every size exported as WebP, PNG option, crop without stretching, watermark only in the bottom-right corner, the AI-generated metadata label in WebP and PNG and the switch to turn it off.
- **CLI:** offline mock runs end to end (images and video), bad briefs exiting 2, defects only allowed on the mock, the key checks, Keychain item names.
- **fal video provider (36):** the exact request bodies (text-to-video, image-to-video as a data URI, PixVerse negative prompt and audio switch), the webhook query, the owner/app status and result paths, queue states, every error mapping (401, 402, 403 locked balance, 422 safety vs bad input, 429, 5xx, network), a failed job, downloads, worst-case and measured-length pricing, impossible requests refused before spending.
- **Video checks (18, real ffmpeg):** probe, black, frozen, too short, too long, wrong shape and unreadable clips caught; frames; stitching mixed shapes without stretching, with and without audio; the AI label read back from the MP4 and the sidecar; image-to-video starting on the still.
- **Video runner (40):** the full film (MP4, SRT timings, sidecar, disclosure), the prompt contents, a second run reusing clips for $0, the cost cap and a $0 cap, the kill switch, a failed job and each bad clip being redone with feedback, giving up and not stitching, partial stitching, a poll timeout resumed later without resubmitting, a lost submit stopping for a decision until `--resubmit-unknown`, 429 retried, a bad key aborting, Claude rejecting a clip and the reasons reaching the next prompt, stills from an image run; and the money-safety rules: a 502 on submit not retried, a status error never buying a second clip, unfinished jobs reserved against the cap, a rejected request never bought again on a re-run, a failed review keeping the paid clip, errors recorded instead of crashing, the model's soundtrack dropped from clips unless kept, two job-store writers not erasing each other.
- **Video parts (36):** brief validation, Claude's shot plan (request shape, the story passed as data, repairs, refusals), SRT writing and strict parsing, the job store, the webhook handler (repeats dropped, payload never trusted), alerts and heartbeat, the cost estimate, the frame review.

GitHub Actions installs ffmpeg and runs lint, the tests, an offline image run and an offline video run on Python 3.12 (exact versions from `requirements.lock`, then `pip-audit`) and Python 3.9 (the ranges in `requirements.txt`). Actions are pinned to commit SHAs.

## Status

Tested live on 4 November 2026 (manifests and output under [docs/live-2026-11-04](docs/live-2026-11-04)):

- **Real images from Ideogram 3.0** (turbo), checked by real Claude (`claude-sonnet-5-5`): the three assets in `examples/brief.yaml` (a 1080x1080 post with "FRESH ROAST", a 1200x628 banner with a waving hand and "WELCOME BACK", a 1080x1920 story with "NEW BEANS") were each accepted on the first attempt with a score of 9. Ideogram's own quote was $0.03 per image. Total: images $0.09 + QA $0.0155 = **$0.1055** against a $0.60 cap. All three texts were spelled correctly and the hand has four fingers and a thumb (checked by eye as well as by Claude). Final files: 5 sizes as WebP and PNG, watermarked ([banner](media/web-banner-final.png)).
- **QA rejecting real defects, live:** the mock provider drew the same brief with injected faults and real Claude reviewed them. It rejected "RFESH RQAST" (score 3) and the regenerated image passed; it rejected a magenta and neon-green palette as off-brand (score 2) and the regenerated image passed; it rejected the cartoon hand three times (six fingers, then a detached stick-like thumb), so that asset was correctly marked failed after 3 attempts. 7 QA calls, **$0.0458**.
- At that time 79 tests passed on Python 3.12 and 3.9 (223 now, with video); `ruff` is clean.

**Video: one live clip on fal.ai, 22 November 2026** (manifest, clip and contact sheet under [docs/live-2026-11-22/fal-video](docs/live-2026-11-22/fal-video)):

![Live fal.ai clip: first, middle and last frame, and Claude's verdict](docs/live-2026-11-22/fal-video/frames_contact_sheet.png)

- **One real image-to-video clip** from MiniMax H3 Max Turbo (768p, 9:16), started from the 4 November Ideogram "NEW BEANS" still, sent as a data URI through fal's queue API. fal returned a 5.18 s, 768x1344, 24 fps H.264 [clip](docs/live-2026-11-22/fal-video/leaf-sway_a1.mp4) in about 18 seconds; ffprobe, blackdetect and freezedetect passed it and it decodes end to end. The sun glows and rises, the camera pushes in slowly.
- **Cost:** fal's balance went from $10.00 to $9.85, so the clip cost **$0.15**. The pipeline's own figure was $0.2074 (the list price, $0.04/s, times the measured length), checked against a $0.30 cap with `--max-attempts 1`: the cap errs on the safe side.
- **Claude's frame review rejected it (score 3), and it was right to.** The test brief asked to keep the still's "NEW BEANS" headline while the prompt builder adds "no on-screen text", and the plant barely sways. Claude caught the conflict, the small logo in the corner and the weak motion, and wrote feedback for the next attempt. QA cost $0.0112. With `--max-attempts 1` no second clip was bought, so the run ends "failed (no clip passed)", which is the behaviour a client wants from a cap.
- Not run for real yet: fal webhooks, PixVerse, the Claude shot planner on a story, a multi-shot stitch of real clips.

**Not proven live yet:**

- Only one real image provider (Ideogram) has been run. The live batch was 3 images; large batches, real rate limiting and a real empty-wallet 402 were only tested against mocked responses.
- Claude's QA is good but not perfect: it is a strong first filter, not a replacement for a person signing off on what gets published.

Honest limits:

- Ideogram renders at its own resolutions (for example 736x1312 for 9:16), so the 1080x1920 story is upscaled. Use `--speed quality` or an upscaler where print-sharp output matters.
- The QA cost estimate used by the cap is a fixed $0.02 per review; real reviews cost about $0.005 to $0.007 each.
- The mock provider draws simple shapes for offline tests and demos; it is not meant to look good.

## Stack

Python 3.9+ · Ideogram API (3.0) · fal.ai queue API (MiniMax H3 Max Turbo, PixVerse V6) · Anthropic Claude API (vision, structured outputs) · ffmpeg / ffprobe · Pillow · PyYAML · requests · pytest + responses · GitHub Actions

## Licence

MIT

---
Part of a small portfolio of tested automation/AI builds; see [ParishSynthMind](https://github.com/ParishSynthMind) for the others.
