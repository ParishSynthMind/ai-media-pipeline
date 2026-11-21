# Which video API? (research, 21 Nov 2026)

Read on each vendor's own pages on 21 Nov 2026 (most pages show no date of their own). Prices change; check before quoting.

**Why fal.ai is the default here:** one key and one queue API reach most of the video models job posts name (MiniMax, Kling, Seedance, PixVerse, Wan...), webhooks are built in, billing is per second with no subscription, and a 5-second 768p clip on MiniMax H3 Max Turbo is about $0.20. Replicate's P-Video is cheaper per clip ($0.10) but needs a card and a $5 minimum; Kling direct needs a prepaid pack; Runway needs a $10 minimum; Veo is now only on Vertex AI (removed from the Gemini API on 22 Oct 2026) and makes 4, 6 or 8 s clips.

## The options compared (5-second clip)

| Provider | Cheapest sensible 5 s clip | Free credits | Card / minimum | Text + image to video | 16:9 and 9:16 | Audio | Webhook | Notes |
|---|---|---|---|---|---|---|---|---|
| **fal.ai** | MiniMax H3 Max Turbo 768p **$0.20** (480p $0.125); PixVerse V6 720p $0.225; Kling 2.6 Pro $0.35 | Not published (3rd parties say ~$20, unconfirmed) | Prepaid; minimum not published | Yes | Yes | H3 includes a soundtrack free | Yes (`fal_webhook`, may arrive twice) | 2 concurrent jobs for a new account; commercial-use badge per model; terms 8 Sep 2026 |
| **Replicate** | prunaai/p-video 720p **$0.10** ($0.025 draft) | None confirmed | Card required, $5 minimum, prepaid since Jul 2025 | Yes | Yes | Yes | Yes (`webhook_events_filter`) | Output links deleted after 1 hour; terms 1 Apr 2026 give commercial rights subject to the model licence |
| **MiniMax direct** | H3-Lite 480p **$0.13** (768p $0.20) | Trial credits said to vary (3rd party) | Not confirmed | Yes | Yes | On by default | Yes (callback with 3 s challenge) | Same model family fal hosts; sign-up rules for UAE not confirmed |
| **Kling direct** | Kling 2.5 Turbo 720p **$0.21** | Not confirmed | Prepaid pack first: trial ~$9.80 (one blog), standard packs from $700 | Yes | Yes | 3.0 Turbo with audio $0.56 | Yes (signed callbacks) | Clearest terms: commercial use not restricted, you own outputs, watermark off by default (effective 21 Apr 2026) |
| **Runway API** | gen4_turbo **$0.25**; grok_imagine_1_5_lite 720p $0.16 (image-to-video only) | None | $10 minimum, card via Stripe | Yes (per model) | Yes | Some models, extra cost | Not found (polling `GET /v1/tasks/{id}`) | Tier 1: 1-2 concurrent, $100/month cap |
| **Luma API (Ray 3.2)** | 720p 100 credits; **dollar value of a credit not published** | Not stated | "No minimum spend"; card not stated | Yes | Yes | Not documented | No (polling) | Output link lasts 1 hour |
| **Google Veo (Vertex AI)** | Veo 3.1 Fast 4 s 720p **$0.32** silent / $0.40 with audio; Veo 3.1 Lite (Preview) 4 s $0.12 | $300 welcome credit NO LONGER covers Vertex AI for sign-ups from 16 Nov 2026 | Google Cloud billing account with a card | Yes | Yes | Yes | No (long-running operation, polled) | Clips are 4, 6 or 8 s only (no 5 s); SynthID + C2PA; us-central1 only |
| **Gemini API** | Veo removed: all Veo models on the Gemini API shut down by 22 Oct 2026. Replacement `gemini-omni-1.2-flash` ~$0.35 for 5 s, paid tier only | Free tier: no video | Paid tier = billing | Yes | Yes | Yes | No | A free models.list call on 21 Nov showed no Veo model |
| **Pika** | Public API at dev.pika.art, now a gateway to many models; price only via its live catalog | No free tier | Paid balance; possibly a $10/month "API Club" (press, unconfirmed) | Yes | Not stated | Not stated | Yes (signed, retried ~55 h) | |
| **Stability AI** | Video API **discontinued** 24 Jul 2025 (self-host weights only) | | | | | | | |
| **Atlabs** | **No public developer API** (site and help centre mention none) | | | | | | | Browser editor only |
| **ElevenLabs** | Not a video generator (voice/narration) | | | | | | | |

## Sources (all read 21 Nov 2026)
- fal: fal.ai/models/minimax/h3-max-turbo/text-to-video/llms.txt (standard price from 16 Nov 2026), fal.ai/models/fal-ai/pixverse/v6/text-to-video/llms.txt, fal.ai/pricing, fal.ai/docs/model-apis/faq, fal.ai/docs/documentation/model-apis/pricing, fal.ai/docs/model-apis/model-endpoints/queue, fal terms (dated 8 Sep 2026).
- Replicate: replicate.com/prunaai/p-video, replicate.com/pricing, replicate.com/docs/topics/billing/prepaid-credit, replicate.com/changelog/2025-07-29-prepaid-credit, replicate.com/docs/topics/predictions/rate-limits, replicate.com/docs/reference/http, terms (1 Apr 2026).
- Runway: docs.dev.runwayml.com/guides/pricing.md, /usage/tiers.md, /usage/autobilling.md, /llms-full.txt.
- Luma: docs.agents.lumalabs.ai/guides/pricing, /videos/generation, /faq, /rate-limits.
- Google: aistudio.google.com/docs/video, /docs/deprecations.md, /docs/pricing, /docs/available-regions (UAE listed); docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate (updated 20 Nov 2026); cloud.google.com/vertex-ai/generative-ai/pricing; cloud.google.com/free/docs/free-cloud-features (updated 13 Nov 2026).
- Kling: kling.ai/document-api/pricing/base/video.md, /guides/get-started/quick-start.md, /guides/protocols/paid-service.md (effective 21 Apr 2026), /api/get-started/callbacks.md, /api/get-started/concurrency-rules.md, /api/video/o1/video-omni.md; trial pack figure from wireflow.ai blog (10 Oct 2026).
- MiniMax: platform.minimax.io/docs/guides/pricing-paygo, /docs/guides/rate-limits, /docs/api-reference/video-generation-v2-create.
- Pika: dev.pika.art/llms.txt. Stability: kb.stability.ai/knowledge-base/how-to-access-stable-video-diffusion. Atlabs: atlabs.ai, help.atlabs.ai.

