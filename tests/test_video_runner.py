import io
import json

import pytest
from PIL import Image

from media_pipeline.providers.base import AuthenticationError, TransientProviderError
from media_pipeline.providers.mock_video import MockVideoProvider
from media_pipeline.video import ffmpeg
from media_pipeline.video.brief import video_brief_from_dict
from media_pipeline.video.jobs import UNKNOWN, JobStore
from media_pipeline.video.qa import VideoVerdict
from media_pipeline.video.runner import prepare_still, run_video, still_from_run
from media_pipeline.video.subtitles import parse_srt

pytestmark = pytest.mark.skipif(not ffmpeg.shutil.which("ffmpeg"), reason="ffmpeg not installed")


def brief(n=2, **kw):
    data = {"title": "Test Film", "brand": {"name": "Brand", "colours": ["#1F6F5C", "#F2B134"]},
            "style": "flat vector", "aspect_ratio": "16:9", "resolution": "480p",
            "characters": [{"name": "Leaf", "description": "a green leaf with dot eyes"}],
            "negative_prompt": "text, watermark",
            "shots": [{"id": f"s{i + 1}", "prompt": f"Leaf does thing {i + 1}", "duration": 2,
                       "caption": f"Caption {i + 1}"} for i in range(n)]}
    data.update(kw)
    return video_brief_from_dict(data)


def run(tmp_path, b=None, provider=None, **kw):
    kw.setdefault("max_cost", 10.0)
    kw.setdefault("run_id", "r1")
    return run_video(b or brief(), provider or MockVideoProvider(), tmp_path, poll_interval=0,
                     sleep=lambda s: None, **kw)


def test_happy_path_outputs(tmp_path):
    m = run(tmp_path)
    assert m["status"] == "completed" and m["totals"]["accepted"] == 2
    rd = tmp_path / "r1"
    video = rd / m["outputs"]["video"]
    p = ffmpeg.probe(video)
    assert (p.width, p.height) == (1280, 720) and p.duration == pytest.approx(4.0, abs=0.3) and not p.has_audio
    assert p.tags["ai_generated"] == "true"
    cues = parse_srt((rd / m["outputs"]["subtitles"]).read_text())
    assert [c.text for c in cues] == ["Caption 1", "Caption 2"] and cues[1].start == pytest.approx(2.0, abs=0.1)
    assert json.loads((rd / m["outputs"]["ai_label"]).read_text())["clips"] == ["01_s1.mp4", "02_s2.mp4"]
    assert (rd / m["outputs"]["disclosure_text"]).read_text().startswith("This video was made with AI")
    assert json.loads((rd / "manifest.json").read_text())["status"] == "completed"


def test_prompt_carries_style_character_and_avoid_list(tmp_path):
    prov = MockVideoProvider()
    run(tmp_path, provider=prov)
    p = prov.submitted[0].prompt
    assert "Style: flat vector." in p and "Leaf looks exactly like this" in p
    assert "No on-screen text" in p and p.endswith("Avoid: text, watermark.")


def test_second_run_reuses_clips_for_free(tmp_path):
    prov = MockVideoProvider(cost_per_second=0.05)
    m1 = run(tmp_path, provider=prov)
    assert m1["totals"]["provider_cost_usd"] == pytest.approx(0.2, abs=0.02)
    m2 = run(tmp_path, provider=prov, run_id="r2")
    assert m2["status"] == "completed" and m2["totals"]["reused_clips"] == 2
    assert m2["totals"]["provider_cost_usd"] == 0 and len(prov.submitted) == 2


def test_cost_cap_stops_before_submitting(tmp_path):
    prov = MockVideoProvider(cost_per_second=0.10)
    m = run(tmp_path, provider=prov, max_cost=0.25)  # each 2 s clip estimates $0.20
    assert m["status"] == "stopped_cost_cap" and len(prov.submitted) == 1
    assert m["shots"][1]["status"] == "not_run" and m["totals"]["total_cost_usd"] <= 0.25


def test_zero_cap_never_calls_a_paid_provider(tmp_path):
    prov = MockVideoProvider(cost_per_second=0.01)
    m = run(tmp_path, provider=prov, max_cost=0)
    assert m["status"] == "stopped_cost_cap" and prov.submitted == []


def test_kill_switch(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_GENERATION_DISABLED", "1")
    prov = MockVideoProvider()
    m = run(tmp_path, provider=prov)
    assert m["status"] == "disabled" and prov.submitted == []


def test_failed_job_retries_with_feedback(tmp_path):
    prov = MockVideoProvider(defects=["s1:fail@1"])
    m = run(tmp_path, provider=prov)
    s1 = m["shots"][0]
    assert s1["status"] == "accepted" and s1["accepted_attempt"] == 2
    assert "failed at the provider" in s1["attempts"][0]["error"]
    assert "Fix these problems" in prov.submitted[1].prompt


@pytest.mark.parametrize("defect", ["black", "frozen", "short", "wrong_shape"])
def test_bad_clip_rejected_by_verification_then_redone(tmp_path, defect):
    m = run(tmp_path, provider=MockVideoProvider(defects=[f"s1:{defect}@1"]))
    a1 = m["shots"][0]["attempts"][0]
    assert a1["error"].startswith("verification failed") and not a1["accepted"]
    assert m["shots"][0]["status"] == "accepted" and m["status"] == "completed"


def test_paid_but_rejected_clip_still_counts_toward_cost(tmp_path):
    m = run(tmp_path, provider=MockVideoProvider(cost_per_second=0.05, defects=["s1:black@1"]))
    assert m["shots"][0]["attempts"][0]["cost_usd"] > 0
    assert m["totals"]["provider_cost_usd"] == pytest.approx(0.3, abs=0.03)


def test_gives_up_after_max_attempts_and_does_not_stitch(tmp_path):
    m = run(tmp_path, provider=MockVideoProvider(defects=["s1:black"]), max_attempts=2)
    assert m["shots"][0]["status"] == "failed" and len(m["shots"][0]["attempts"]) == 2
    assert m["status"] == "partial" and "video" not in m["outputs"]


def test_allow_partial_stitches_what_passed(tmp_path):
    m = run(tmp_path, provider=MockVideoProvider(defects=["s1:black"]), allow_partial=True)
    assert m["status"] == "partial" and "video" in m["outputs"]


def test_all_shots_failing_is_failed(tmp_path):
    m = run(tmp_path, b=brief(1), provider=MockVideoProvider(defects=["s1:fail"]))
    assert m["status"] == "failed" and m["totals"]["accepted"] == 0


def test_poll_timeout_then_resume_without_resubmitting(tmp_path):
    clock = iter(range(0, 10_000, 100))
    prov = MockVideoProvider(defects=["s1:stuck"])
    m = run_video(brief(1), prov, tmp_path, max_cost=5, run_id="a", poll_interval=0, poll_timeout=250,
                  sleep=lambda s: None, clock=lambda: next(clock))
    assert m["status"] == "incomplete" and m["shots"][0]["status"] == "timed_out"
    assert len(prov.submitted) == 1
    store = JobStore(tmp_path / "video-jobs.json")
    assert list(store.data["jobs"].values())[0]["status"] == "submitted"
    prov.jobs[m["shots"][0]["attempts"][0]["job_id"]]["defect"] = None  # the job finishes at the provider
    m2 = run(tmp_path, b=brief(1), provider=prov, run_id="b")
    assert m2["status"] == "completed" and len(prov.submitted) == 1
    assert m2["shots"][0]["attempts"][0].get("resumed") is True


def test_lost_submit_stops_for_a_decision(tmp_path):
    prov = MockVideoProvider(defects=["s1:lost"])
    m = run(tmp_path, provider=prov)
    assert m["status"] == "needs_decision" and "resubmit-unknown" in m["stop_reason"]
    store = JobStore(tmp_path / "video-jobs.json")
    assert [r["status"] for r in store.data["jobs"].values()] == [UNKNOWN]
    m2 = run(tmp_path, provider=prov, run_id="r2")  # re-run without the flag: still refuses
    assert m2["status"] == "needs_decision" and len(prov.submitted) == 1
    m3 = run(tmp_path, provider=prov, run_id="r3", resubmit_unknown=True)
    assert m3["status"] == "completed" and len(prov.submitted) == 3


class RateLimitedOnce(MockVideoProvider):
    def __init__(self):
        super().__init__()
        self.failed = False

    def submit(self, request, webhook_url=None):
        if not self.failed:
            self.failed = True
            raise TransientProviderError("429", status_code=429)
        return super().submit(request, webhook_url)


def test_http_429_on_submit_is_retried(tmp_path):
    sleeps = []
    m = run_video(brief(1), RateLimitedOnce(), tmp_path, max_cost=5, run_id="x", poll_interval=0,
                  sleep=sleeps.append)
    assert m["status"] == "completed" and sleeps and sleeps[0] > 0


class BadKey(MockVideoProvider):
    def submit(self, request, webhook_url=None):
        raise AuthenticationError("bad key", status_code=401)


def test_bad_key_aborts_the_run(tmp_path):
    m = run(tmp_path, provider=BadKey())
    assert m["status"] == "aborted_provider" and "401" in m["stop_reason"]
    assert m["shots"][1]["status"] == "not_run"


def test_request_the_model_cannot_do_fails_cleanly(tmp_path):
    b = brief(1, aspect_ratio="21:9")
    m = run(tmp_path, b=b, provider=MockVideoProvider())
    assert m["status"] == "completed"  # the mock accepts 21:9
    from media_pipeline.providers.fal_video import FalVideoProvider

    m2 = run(tmp_path, b=brief(1, resolution="360p"), provider=FalVideoProvider("k"), run_id="f")
    assert m2["status"] == "failed" and "request not possible" in m2["shots"][0]["attempts"][0]["error"]


class ScriptedQA:
    model = "fake-video-qa"
    min_score = 7

    def __init__(self, passes):
        self.passes = list(passes)
        self.calls = []

    def estimate_cost(self):
        return 0.01

    def review(self, frames, prompt, brand_name):
        self.calls.append(len(frames))
        ok = self.passes.pop(0) if self.passes else True
        return VideoVerdict(ok, not ok, False, True, False, 9 if ok else 3,
                            [] if ok else ["the leaf melted"], passed=ok, cost_usd=0.01)


def test_qa_rejection_feeds_next_attempt(tmp_path):
    prov, qa = MockVideoProvider(), ScriptedQA([False, True, True])
    m = run(tmp_path, provider=prov, qa=qa)
    assert m["status"] == "completed" and m["shots"][0]["accepted_attempt"] == 2
    assert "the leaf melted" in prov.submitted[1].prompt and qa.calls[0] >= 2
    assert m["totals"]["qa_cost_usd"] == pytest.approx(0.03)


def test_webhook_url_is_passed_to_the_provider(tmp_path):
    prov = MockVideoProvider()
    run(tmp_path, b=brief(1), provider=prov, webhook_url="https://hooks.example/fal")
    assert prov.webhooks == ["https://hooks.example/fal"]


def test_keep_audio_and_no_label(tmp_path):
    m = run(tmp_path, keep_audio=True, ai_label=False)
    p = ffmpeg.probe(tmp_path / "r1" / m["outputs"]["video"])
    assert p.has_audio and "ai_generated" not in p.tags and "ai_label" not in m["outputs"]


def test_no_captions_means_no_srt(tmp_path):
    b = brief(1)
    b.shots[0].caption = None
    m = run(tmp_path, b=b)
    assert "subtitles" not in m["outputs"]


def png_bytes(w, h, colour=(242, 177, 52)):
    """A still with some detail (a plain colour would zoom into a 'frozen' clip, correctly rejected)."""
    from PIL import ImageDraw

    img = Image.new("RGB", (w, h), colour)
    d = ImageDraw.Draw(img)
    for i in range(0, w, 40):
        d.line([(i, 0), (w - i, h)], fill=(31, 111, 92), width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_prepare_still_crops_to_shape():
    out = Image.open(io.BytesIO(prepare_still(png_bytes(1080, 1080), "9:16")))
    assert out.size == (768, 1366) and out.format == "PNG"


def test_image_to_video_from_an_image_run(tmp_path):
    stills = tmp_path / "stills"
    (stills / "final").mkdir(parents=True)
    (stills / "final" / "hero_v1_1200x800.png").write_bytes(png_bytes(1200, 800))
    (stills / "manifest.json").write_text(json.dumps({"assets": [
        {"asset_id": "hero", "status": "accepted",
         "files": [{"path": "final/hero_v1_1200x800.png", "width": 1200, "height": 800}]}]}))
    assert still_from_run(stills, "hero").name == "hero_v1_1200x800.png"
    b = brief(1)
    b.shots[0].from_asset = "hero"
    prov = MockVideoProvider()
    m = run(tmp_path / "out", b=b, provider=prov, stills_run=stills)
    assert m["shots"][0]["mode"] == "image-to-video" and prov.submitted[0].start_image
    with pytest.raises(FileNotFoundError):
        still_from_run(stills, "missing")


def test_from_asset_without_stills_run_fails_that_shot(tmp_path):
    b = brief(2)
    b.shots[0].from_asset = "hero"
    m = run(tmp_path, b=b)
    assert m["shots"][0]["status"] == "failed" and "--stills-run" in m["shots"][0]["failure_reason"]
    assert m["shots"][1]["status"] == "accepted"


def test_start_image_path_relative_to_brief(tmp_path):
    (tmp_path / "still.png").write_bytes(png_bytes(800, 450))
    b = brief(1)
    b.shots[0].start_image = "still.png"
    b.base_dir = tmp_path
    m = run(tmp_path / "out", b=b)
    assert m["shots"][0]["mode"] == "image-to-video" and m["status"] == "completed"


def test_plain_still_zooms_into_a_frozen_clip_and_is_rejected(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (800, 450), (242, 177, 52)).save(buf, format="PNG")
    (tmp_path / "flat.png").write_bytes(buf.getvalue())
    b = brief(1)
    b.shots[0].start_image = "flat.png"
    b.base_dir = tmp_path
    m = run(tmp_path / "out", b=b, max_attempts=1)
    assert m["status"] == "failed" and "frozen" in m["shots"][0]["attempts"][0]["error"]


def test_bad_max_attempts(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, max_attempts=0)


# ---- money safety (fixes from the fresh-eyes review, 21 Nov 2026) -------------------------
class Http5xxOnSubmit(MockVideoProvider):
    def submit(self, request, webhook_url=None):
        self.submitted.append(request)
        raise TransientProviderError("502 bad gateway", status_code=502)


def test_gateway_error_on_submit_is_not_retried(tmp_path):
    prov = Http5xxOnSubmit()
    sleeps = []
    m = run_video(brief(1), prov, tmp_path, max_cost=5, run_id="g", poll_interval=0, sleep=sleeps.append)
    assert m["status"] == "needs_decision" and len(prov.submitted) == 1 and sleeps == []


class PollBreaks(MockVideoProvider):
    broken = True

    def poll(self, job_id):
        if self.broken:
            from media_pipeline.providers.base import ProviderError

            raise ProviderError("status: HTTP 404", status_code=404)
        return super().poll(job_id)


def test_poll_error_never_buys_a_second_clip(tmp_path):
    prov = PollBreaks()
    m = run(tmp_path, b=brief(1), provider=prov, max_attempts=3)
    assert m["status"] == "incomplete" and m["shots"][0]["status"] == "pending" and len(prov.submitted) == 1
    prov.broken = False
    m2 = run(tmp_path, b=brief(1), provider=prov, run_id="r2")
    assert m2["status"] == "completed" and len(prov.submitted) == 1


def test_unfinished_jobs_are_reserved_against_the_cap(tmp_path):
    clock = iter(range(0, 100_000, 100))
    prov = MockVideoProvider(cost_per_second=0.10, defects=["s1:stuck", "s2:stuck"])
    m = run_video(brief(3), prov, tmp_path, max_cost=0.45, run_id="c", poll_interval=0, poll_timeout=150,
                  sleep=lambda s: None, clock=lambda: next(clock))
    # s1 times out but its $0.20 stays reserved; so does s2's; s3 would go over $0.45
    assert len(prov.submitted) == 2 and m["status"] == "stopped_cost_cap"
    assert m["totals"]["provider_cost_usd"] == pytest.approx(0.40)


def test_rerun_never_rebuys_a_rejected_attempt(tmp_path):
    prov = MockVideoProvider(defects=["s1:black"])
    m = run(tmp_path, b=brief(1), provider=prov, max_attempts=2)
    assert m["status"] == "failed" and len(prov.submitted) == 2
    m2 = run(tmp_path, b=brief(1), provider=prov, run_id="r2", max_attempts=3)
    assert len(prov.submitted) == 3  # attempts 1 and 2 skipped (saved feedback), only attempt 3 is new
    assert [a.get("skipped", False) for a in m2["shots"][0]["attempts"]] == [True, True, False]
    assert "black" in prov.submitted[2].prompt


class BrokenReview(ScriptedQA):
    def review(self, frames, prompt, brand_name):
        return VideoVerdict(False, False, False, False, False, 1, ["cut off"], passed=False, cost_usd=0.01,
                            error="review not usable (max_tokens)")


def test_a_failed_review_keeps_the_paid_clip(tmp_path):
    prov = MockVideoProvider()
    m = run(tmp_path, b=brief(1), provider=prov, qa=BrokenReview([]))
    assert m["status"] == "incomplete" and m["shots"][0]["status"] == "needs_review" and len(prov.submitted) == 1
    m2 = run(tmp_path, b=brief(1), provider=prov, run_id="r2", qa=ScriptedQA([True]))
    assert m2["status"] == "completed" and len(prov.submitted) == 1 and m2["totals"]["reused_clips"] == 1


def test_processing_error_is_recorded_not_a_crash(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(ffmpeg, "extract_frames", boom)
    m = run(tmp_path)
    assert m["status"] == "failed" and "disk full" in m["shots"][0]["failure_reason"]


def test_unexpected_crash_still_finishes_the_manifest(tmp_path, monkeypatch):
    import media_pipeline.video.runner as runner_mod

    def boom(*a, **k):
        raise RuntimeError("stitch exploded")

    monkeypatch.setattr(runner_mod, "_assemble", boom)
    m = run(tmp_path)
    assert m["status"] == "crashed" and "stitch exploded" in m["stop_reason"]
    assert json.loads((tmp_path / "r1" / "manifest.json").read_text())["status"] == "crashed"


def test_clip_audio_dropped_unless_kept(tmp_path):
    m = run(tmp_path, b=brief(1), provider=MockVideoProvider(audio=True))
    assert not ffmpeg.probe(tmp_path / "r1" / m["shots"][0]["clip"]).has_audio
    m2 = run(tmp_path / "k", b=brief(1), provider=MockVideoProvider(audio=True), keep_audio=True)
    assert ffmpeg.probe(tmp_path / "k" / "r1" / m2["shots"][0]["clip"]).has_audio


def test_kill_switch_leaves_no_shot_in_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("VIDEO_GENERATION_DISABLED", "1")
    m = run(tmp_path)
    assert all(s["status"] == "not_run" for s in m["shots"])


def test_two_store_objects_do_not_erase_each_other(tmp_path):
    a = JobStore(tmp_path / "jobs.json")
    b = JobStore(tmp_path / "jobs.json")  # e.g. a webhook receiver loaded earlier
    a.put("k1", status="submitted", job_id="j1")
    b.mark_webhook("j0")
    b.put("k2", status="submitted", job_id="j2")
    fresh = JobStore(tmp_path / "jobs.json")
    assert set(fresh.data["jobs"]) == {"k1", "k2"} and fresh.data["webhooks_seen"] == ["j0"]
