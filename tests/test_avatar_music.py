"""Avatar (talking head, lip sync) and music modules: fal queue client, providers, runners, CLI.

fal is mocked with `responses`; the mock providers make real WAV/MP4 files with ffmpeg, so the
audio and video checks run on real media.
"""
import io
import json
import shutil

import pytest
import requests
import responses
from PIL import Image, ImageDraw

from media_pipeline.audio import check_audio, sniff_audio_ext
from media_pipeline.avatar import AVATAR_DISCLOSURE, ConsentError, make_avatar
from media_pipeline.cli import main
from media_pipeline.music import make_music
from media_pipeline.providers.avatar import (
    AvatarRequest,
    FalAvatarProvider,
    MockAvatarProvider,
    Speech,
    estimate_speech_seconds,
)
from media_pipeline.providers.base import AuthenticationError, InsufficientFundsError, ProviderError
from media_pipeline.providers.fal_queue import FalQueue, SubmitUnknownError
from media_pipeline.providers.fal_video import QUEUE_BASE
from media_pipeline.providers.music import FalMusicProvider, MockMusicProvider, MusicRequest
from media_pipeline.video.qa import VideoVerdict

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")

TEXT = "Hi, I'm Juno from Juniper and Ash. Our new beans land on Friday."
ACE = f"{QUEUE_BASE}/fal-ai/ace-step/prompt-to-audio"
ACE_APP = f"{QUEUE_BASE}/fal-ai/ace-step/requests"
TTS = f"{QUEUE_BASE}/fal-ai/kokoro/american-english"
TTS_APP = f"{QUEUE_BASE}/fal-ai/kokoro/requests"
OMNI = f"{QUEUE_BASE}/fal-ai/bytedance/omnihuman/v1.5"
OMNI_APP = f"{QUEUE_BASE}/fal-ai/bytedance/requests"


def face_png() -> bytes:
    im = Image.new("RGB", (512, 640), (40, 90, 80))
    d = ImageDraw.Draw(im)  # a face-ish shape with edges, so the mock's slow zoom is visible motion
    d.ellipse((136, 120, 376, 420), fill=(230, 200, 170))
    for x in (200, 300):
        d.ellipse((x - 14, 230, x + 14, 258), fill=(30, 30, 30))
    d.rectangle((210, 330, 302, 350), fill=(160, 60, 60))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def wav(seconds=4.0) -> bytes:
    return MockMusicProvider().generate(MusicRequest("tone", seconds)).audio


def queue(**kw):
    return FalQueue("test-key", sleep=lambda s: None, **kw)


def add_job(base, app, rid, result, polls=1):
    responses.add(responses.POST, base, json={"request_id": rid})
    for _ in range(polls):
        responses.add(responses.GET, f"{app}/{rid}/status", json={"status": "IN_PROGRESS"})
    responses.add(responses.GET, f"{app}/{rid}/status", json={"status": "COMPLETED"})
    responses.add(responses.GET, f"{app}/{rid}", json=result)


# -- fal queue client -----------------------------------------------------------------------------------

def test_queue_needs_a_key():
    with pytest.raises(AuthenticationError):
        FalQueue("")


@responses.activate
def test_queue_run_happy_path_and_auth_header():
    add_job(ACE, ACE_APP, "r1", {"audio": {"url": "https://cdn.example/a.wav"}}, polls=2)
    rid, result = queue().run("fal-ai/ace-step/prompt-to-audio", {"prompt": "x"}, poll_interval=0)
    assert rid == "r1" and result["audio"]["url"].endswith("a.wav")
    assert responses.calls[0].request.headers["Authorization"] == "Key test-key"
    assert json.loads(responses.calls[0].request.body) == {"prompt": "x"}


@responses.activate
def test_submit_with_no_answer_is_not_retried():
    # the job may already be queued and billed: never resubmit blindly
    responses.add(responses.POST, ACE, body=requests.ConnectionError("reset"))
    with pytest.raises(SubmitUnknownError, match="may be queued"):
        queue().submit("fal-ai/ace-step/prompt-to-audio", {})
    assert len(responses.calls) == 1


@responses.activate
def test_submit_rejected_with_503_is_retried():
    responses.add(responses.POST, ACE, status=503, json={"detail": "busy"})
    responses.add(responses.POST, ACE, json={"request_id": "r2"})
    assert queue().submit("fal-ai/ace-step/prompt-to-audio", {}) == "r2"


@responses.activate
def test_empty_wallet_stops_at_once():
    responses.add(responses.POST, ACE, status=403, json={"detail": "User is locked. Reason: Exhausted balance."})
    with pytest.raises(InsufficientFundsError):
        queue().submit("fal-ai/ace-step/prompt-to-audio", {})
    assert len(responses.calls) == 1


@responses.activate
def test_failed_job_result_is_an_error():
    responses.add(responses.POST, ACE, json={"request_id": "r3"})
    responses.add(responses.GET, f"{ACE_APP}/r3/status", json={"status": "COMPLETED"})
    responses.add(responses.GET, f"{ACE_APP}/r3", status=422, json={"detail": [{"msg": "flagged by safety"}]})
    with pytest.raises(ProviderError, match="flagged"):
        queue().run("fal-ai/ace-step/prompt-to-audio", {}, poll_interval=0)


@responses.activate
def test_poll_timeout():
    clock = iter([0, 0, 1000, 1000])
    responses.add(responses.POST, ACE, json={"request_id": "r4"})
    responses.add(responses.GET, f"{ACE_APP}/r4/status", json={"status": "IN_QUEUE"})
    q = FalQueue("k", sleep=lambda s: None, clock=lambda: next(clock))
    with pytest.raises(ProviderError, match="still IN_QUEUE"):
        q.run("fal-ai/ace-step/prompt-to-audio", {}, poll_interval=0, poll_timeout=10)


# -- audio checks ---------------------------------------------------------------------------------------

def test_audio_checks_catch_short_silent_clipped(tmp_path):
    good, short = tmp_path / "g.wav", tmp_path / "s.wav"
    good.write_bytes(wav(6))
    short.write_bytes(wav(3))
    assert check_audio(good, 6).ok
    assert "length" in check_audio(short, 6).problems[0]
    for defect, word in (("silent", "silent"), ("clipped", "clipped")):
        p = tmp_path / f"{defect}.wav"
        p.write_bytes(MockMusicProvider(defect=defect).generate(MusicRequest("x", 6)).audio)
        assert any(word in x for x in check_audio(p, 6).problems), defect


def test_sniff_audio_ext():
    assert sniff_audio_ext(wav(1)) == ".wav"
    assert sniff_audio_ext(b"ID3\x04rest") == ".mp3"
    assert sniff_audio_ext(b"nonsense") == ".bin"


# -- music --------------------------------------------------------------------------------------------

def test_music_prices_from_the_model_pages():
    ace = FalMusicProvider("k")
    assert ace.estimate_cost(MusicRequest("x", 15)) == pytest.approx(0.003)  # $0.0002/s
    cas = FalMusicProvider("k", model="cassetteai")
    assert cas.estimate_cost(MusicRequest("x", 15)) == pytest.approx(0.02)  # a started minute, $0.02
    with pytest.raises(ValueError, match="5-240"):
        ace.estimate_cost(MusicRequest("x", 2))
    with pytest.raises(ValueError, match="unknown fal music model"):
        FalMusicProvider("k", model="nope")


def test_music_inputs():
    assert FalMusicProvider("k").build_input(MusicRequest("lofi", 12.5, seed=7)) == {
        "prompt": "lofi", "duration": 12.5, "instrumental": True, "seed": 7}
    assert FalMusicProvider("k", model="cassetteai").build_input(MusicRequest("lofi", 12.4)) == {
        "prompt": "lofi", "duration": 12}


@responses.activate
def test_fal_music_end_to_end(tmp_path):
    add_job(ACE, ACE_APP, "m1", {"audio": {"url": "https://cdn.example/m.wav"}, "seed": 42, "tags": "lofi",
                                 "lyrics": "[inst]"})
    responses.add(responses.GET, "https://cdn.example/m.wav", body=wav(12))
    p = FalMusicProvider("k", queue=queue(), poll_interval=0)
    m = make_music(MusicRequest("warm lofi piano", 12), p, tmp_path, max_cost=0.01, run_id="r")
    assert m["status"] == "completed", m["stop_reason"]
    assert m["totals"]["total_cost_usd"] == pytest.approx(0.0024)
    assert m["provider_meta"] == {"seed": 42, "tags": "lofi", "lyrics": "[inst]"}
    side = json.loads((tmp_path / "r" / m["outputs"]["label"]).read_text())
    assert side["ai_generated"] and "Commercial use" in side["licence"]


def test_music_over_cap_pays_nothing(tmp_path):
    p = FalMusicProvider("k", queue=queue())  # no HTTP is mocked: any call would fail the test
    m = make_music(MusicRequest("x", 60), p, tmp_path, max_cost=0.001)
    assert m["status"] == "refused" and "nothing was paid" in m["stop_reason"]


@pytest.mark.parametrize("defect,status", [("short", "failed_checks"), ("silent", "failed_checks"),
                                           ("clipped", "failed_checks"), ("fail", "failed"), (None, "completed")])
def test_music_defects(tmp_path, defect, status):
    m = make_music(MusicRequest("x", 8), MockMusicProvider(defect=defect), tmp_path, max_cost=0)
    assert m["status"] == status


# -- avatar -----------------------------------------------------------------------------------------

def test_avatar_request_needs_one_speech_source():
    with pytest.raises(ValueError):
        AvatarRequest(image=b"x")
    with pytest.raises(ValueError):
        AvatarRequest(image=b"x", text="hi", audio=b"a")
    with pytest.raises(ValueError):
        AvatarRequest(image=b"x", text="   ")


def test_avatar_prices():
    p = FalAvatarProvider("k")
    req = AvatarRequest(image=b"x", text=TEXT)
    secs = estimate_speech_seconds(TEXT)  # 13 words at a slow 2 words/s = 6.5 s
    assert secs == 6.5
    assert p.estimate_cost(req) == pytest.approx(0.02 + 0.16 * 6.5)  # TTS + OmniHuman v1.5 $0.16/s
    assert p.estimate_cost(AvatarRequest(image=b"x", audio=b"a"), audio_seconds=5) == pytest.approx(0.80)
    assert p.max_audio_seconds(AvatarRequest(image=b"x", text="a", resolution="1080p")) == 30
    with pytest.raises(ValueError, match="renders"):
        p.animate_cost(5, AvatarRequest(image=b"x", text="a", resolution="480p"))
    assert FalAvatarProvider("k", model="omnihuman").animate_cost(5, req) == pytest.approx(0.70)


def test_avatar_input_reuses_the_tts_url():
    p = FalAvatarProvider("k")
    req = AvatarRequest(image=b"img", text="hi", prompt="calm", turbo=True)
    body = p.build_input(req, Speech(b"aud", 0.0, url="https://cdn.example/s.wav"))
    assert body["audio_url"] == "https://cdn.example/s.wav"
    assert body["image_url"].startswith("data:image/png;base64,")
    assert body["resolution"] == "720p" and body["prompt"] == "calm" and body["turbo_mode"] is True
    body = p.build_input(AvatarRequest(image=b"img", audio=b"aud"), Speech(b"aud", 0.0))
    assert body["audio_url"].startswith("data:audio/mpeg;base64,")


@responses.activate
def test_fal_avatar_end_to_end(tmp_path):
    speech = MockAvatarProvider().speak(AvatarRequest(image=b"x", text=TEXT))
    clip = MockAvatarProvider().animate(AvatarRequest(image=face_png(), text=TEXT), speech, 5.2).video
    add_job(TTS, TTS_APP, "t1", {"audio": {"url": "https://cdn.example/s.wav"}})
    responses.add(responses.GET, "https://cdn.example/s.wav", body=speech.audio)
    add_job(OMNI, OMNI_APP, "o1", {"video": {"url": "https://cdn.example/v.mp4"}, "duration": 5.2})
    responses.add(responses.GET, "https://cdn.example/v.mp4", body=clip)
    p = FalAvatarProvider("k", queue=queue(), poll_interval=0)
    m = make_avatar(AvatarRequest(image=face_png(), text=TEXT), p, tmp_path, max_cost=1.10, consent=True, run_id="r")
    assert m["status"] == "completed", m["stop_reason"]
    omni_body = json.loads(responses.calls[5].request.body)
    assert omni_body["audio_url"] == "https://cdn.example/s.wav"  # the TTS file is not uploaded again
    assert m["totals"]["total_cost_usd"] == pytest.approx(0.02 + 0.16 * 5.2)
    side = json.loads((tmp_path / "r" / m["outputs"]["label"]).read_text())
    assert side["disclosure_text"] == AVATAR_DISCLOSURE and side["consent_confirmed"]


def test_avatar_needs_consent(tmp_path):
    with pytest.raises(ConsentError):
        make_avatar(AvatarRequest(image=face_png(), text=TEXT), MockAvatarProvider(), tmp_path, 1, consent=False)


def test_avatar_over_cap_pays_nothing(tmp_path):
    p = FalAvatarProvider("k", queue=queue())  # no HTTP mocked
    m = make_avatar(AvatarRequest(image=face_png(), text=TEXT), p, tmp_path, max_cost=0.50, consent=True)
    assert m["status"] == "refused" and "nothing was paid" in m["stop_reason"]


def test_avatar_rechecks_the_cap_with_the_real_speech_length(tmp_path):
    class LongSpeech(MockAvatarProvider):
        def speak(self, request):
            return Speech(wav(9), 0.0)  # far longer than the text suggests

        def animate(self, *a):
            raise AssertionError("must not animate over the cap")

    m = make_avatar(AvatarRequest(image=face_png(), text="Hello there"), LongSpeech(cost_per_second=0.1), tmp_path,
                    max_cost=0.5, consent=True)
    assert m["status"] == "refused" and "only the TTS was paid" in m["stop_reason"]


def test_avatar_audio_over_model_limit(tmp_path):
    p = FalAvatarProvider("k", queue=queue())
    req = AvatarRequest(image=face_png(), audio=wav(35), audio_mime="audio/wav", resolution="1080p")
    m = make_avatar(req, p, tmp_path, max_cost=10, consent=True)
    assert m["status"] == "refused" and "under 30s" in m["stop_reason"]


@pytest.mark.parametrize("defect,status,why", [("no_audio", "failed_checks", "no audio"),
                                               ("short", "failed_checks", "too short"),
                                               ("fail", "failed", "simulated"),
                                               ("tts_fail", "failed", "simulated")])
def test_avatar_defects(tmp_path, defect, status, why):
    m = make_avatar(AvatarRequest(image=face_png(), text=TEXT), MockAvatarProvider(defect=defect), tmp_path, 0,
                    consent=True)
    assert m["status"] == status and why in m["stop_reason"]


def test_avatar_with_supplied_audio_and_failed_frame_review(tmp_path):
    class RejectingQA:
        def estimate_cost(self):
            return 0.0

        def review(self, frames, prompt, brand):
            assert "same person in every frame" in prompt and len(frames) >= 3
            return VideoVerdict(True, True, False, False, False, 3, ["face changes at 2s"], passed=False,
                                cost_usd=0.02, model="fake")

    req = AvatarRequest(image=face_png(), audio=wav(4), audio_mime="audio/wav")
    m = make_avatar(req, MockAvatarProvider(), tmp_path, 0.05, consent=True, qa=RejectingQA())
    assert m["status"] == "failed_checks" and "face changes" in m["stop_reason"]
    assert m["totals"]["qa_cost_usd"] == pytest.approx(0.02) and m["totals"]["total_cost_usd"] == pytest.approx(0.02)
    assert m["tts_model"] is None


# -- CLI ---------------------------------------------------------------------------------------------------

def test_cli_avatar_and_music_offline(tmp_path, capsys):
    img = tmp_path / "face.png"
    img.write_bytes(face_png())
    out = str(tmp_path / "out")
    assert main(["avatar", "--image", str(img), "--text", TEXT, "--i-have-consent", "--max-cost", "0",
                 "--out", out]) == 0
    assert main(["avatar", "--image", str(img), "--text", TEXT, "--max-cost", "0", "--out", out]) == 2
    assert main(["avatar", "--image", str(img), "--text", TEXT, "--provider", "fal", "--max-cost", "1",
                 "--estimate-only"]) in (0, 2)  # 2 only when no FAL_KEY is set
    assert main(["music", "--prompt", "lofi", "--seconds", "8", "--max-cost", "0", "--out", out]) == 0
    assert main(["music", "--prompt", "lofi", "--seconds", "8", "--max-cost", "0", "--out", out,
                 "--mock-defect", "clipped"]) == 1
    printed = capsys.readouterr().out
    assert "disclosure to post with it" in printed and "completed" in printed


def test_loudness_normalisation(tmp_path):
    from media_pipeline.audio import loudness_lufs

    m = make_music(MusicRequest("x", 8), MockMusicProvider(), tmp_path, max_cost=0, loudness=-14, run_id="m")
    assert m["status"] == "completed"
    assert abs(m["loudness_after_lufs"] + 14) < 1.5 and abs(loudness_lufs(tmp_path / "m" / "music.wav") + 14) < 1.5
    a = make_avatar(AvatarRequest(image=face_png(), text=TEXT), MockAvatarProvider(), tmp_path, 0, consent=True,
                    loudness=-14, run_id="a")
    assert a["status"] == "completed", a["stop_reason"]
    assert abs(a["loudness_after_lufs"] + 14) < 1.5 and a["checks"]["video"]["probe"]["has_audio"]


def _flicker_clip(path, audio_delay):
    # the "mouth" box flickers (noise) for 0.5 s of every 1 s; the voice is on for the same 0.5 s,
    # shifted by `audio_delay` seconds
    import subprocess

    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=25:d=4",
                    "-f", "lavfi", "-i", f"aevalsrc='0.5*sin(2*PI*200*t)*lt(mod(t-{audio_delay}\\,1)\\,0.5)'"
                                        ":s=8000:d=4",
                    "-vf", "noise=alls=90:allf=t:enable='lt(mod(t\\,1)\\,0.5)'",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)],
                   check=True, capture_output=True, timeout=60)


def test_lipsync_check_tells_synced_from_unsynced(tmp_path):
    from media_pipeline.lipsync import lipsync_report

    good, bad = tmp_path / "good.mp4", tmp_path / "bad.mp4"
    _flicker_clip(good, 0.0)
    _flicker_clip(bad, 0.4)  # voice 400 ms late: far outside normal sync
    g = lipsync_report(good, (0, 0, 320, 240))
    b = lipsync_report(bad, (0, 0, 320, 240))
    assert g["ok"] and g["best_correlation"] > 0.6 and abs(g["mouth_leads_voice_ms"]) <= 40
    assert not b["ok"] and b["correlation_by_lag_frames"][0] < g["correlation_by_lag_frames"][0] - 0.3
    assert main(["lipsync", str(good), "--mouth", "0,0,320,240", "--json", str(tmp_path / "r.json")]) == 0
    assert main(["lipsync", str(good), "--mouth", "0,0"]) == 2
