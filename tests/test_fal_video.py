import base64
import json

import pytest
import requests
import responses

from media_pipeline.providers.base import (
    AuthenticationError,
    ContentRejectedError,
    InsufficientFundsError,
    ProviderError,
    TransientProviderError,
)
from media_pipeline.providers.fal_video import MODELS, QUEUE_BASE, FalVideoProvider, data_uri, owner_app
from media_pipeline.providers.video import FAILED, QUEUED, RUNNING, SUCCEEDED, VideoJob, VideoRequest

T2V = f"{QUEUE_BASE}/minimax/h3-max-turbo/text-to-video"
I2V = f"{QUEUE_BASE}/minimax/h3-max-turbo/image-to-video"
APP = f"{QUEUE_BASE}/minimax/h3-max-turbo/requests"


def prov(**kw):
    return FalVideoProvider("test-key", **kw)


def req(**kw):
    base = dict(prompt="a leaf on a branch", aspect_ratio="9:16", duration_seconds=5, resolution="768p")
    base.update(kw)
    return VideoRequest(**base)


def test_needs_a_key():
    with pytest.raises(AuthenticationError):
        FalVideoProvider("")


def test_unknown_model():
    with pytest.raises(ValueError, match="unknown fal video model"):
        FalVideoProvider("k", model="nope")


def test_owner_app_paths():
    assert owner_app("minimax/h3-max-turbo/image-to-video") == "minimax/h3-max-turbo"
    assert owner_app("fal-ai/pixverse/v6/text-to-video") == "fal-ai/pixverse"
    with pytest.raises(ValueError):
        owner_app("single")


def test_estimate_includes_overrun_allowance():
    # $0.04/s at 768p, 5 s asked + 0.7 s possible overrun = $0.228 worst case
    assert prov().estimate_cost(req()) == pytest.approx(0.228)
    assert prov().estimate_cost(req(resolution="480p")) == pytest.approx(0.1425)


def test_actual_cost_uses_measured_length():
    assert prov().actual_cost(req(), 5.2) == pytest.approx(0.208)
    assert prov().actual_cost(req(), None) == pytest.approx(0.228)


def test_pixverse_audio_costs_extra():
    p = prov(model="pixverse-v6")
    silent = p.estimate_cost(req(resolution="720p"))
    loud = p.estimate_cost(req(resolution="720p", generate_audio=True))
    assert silent == pytest.approx(0.225) and loud == pytest.approx(0.30)


@pytest.mark.parametrize("bad, msg", [
    (dict(resolution="4k"), "renders"),
    (dict(aspect_ratio="2:1"), "aspect ratio"),
    (dict(duration_seconds=20), "s clips"),
    (dict(duration_seconds=0), "positive"),
])
def test_impossible_requests_rejected_before_spending(bad, msg):
    with pytest.raises(ValueError, match=msg):
        prov().estimate_cost(req(**bad))


def test_text_to_video_body():
    body = prov().build_input(req(seed=7))
    assert body["prompt"] == "a leaf on a branch" and body["aspect_ratio"] == "9:16"
    assert body["resolution"] == "768P" and body["duration"] == 5 and body["seed"] == 7
    assert body["prompt_expansion_mode"] == "disabled" and body["enable_safety_checker"] is True
    assert "image_url" not in body and "negative_prompt" not in body


def test_image_to_video_body_uses_data_uri_and_no_aspect():
    body = prov().build_input(req(start_image=b"\x89PNGfake"))
    assert body["image_url"] == data_uri(b"\x89PNGfake", "image/png")
    assert "aspect_ratio" not in body
    assert prov().endpoint_for(req(start_image=b"x")).endswith("image-to-video")


def test_pixverse_body_negative_prompt_and_integer_duration():
    body = prov(model="pixverse-v6").build_input(req(resolution="720p", duration_seconds=5.4,
                                                     negative_prompt="text", generate_audio=True))
    assert body["duration"] == 5 and isinstance(body["duration"], int)
    assert body["negative_prompt"] == "text" and body["generate_audio_switch"] is True


@responses.activate
def test_submit_returns_request_id_and_sends_key():
    responses.post(T2V, json={"request_id": "abc", "status_url": "x", "response_url": "y"})
    assert prov().submit(req()) == "abc"
    call = responses.calls[0].request
    assert call.headers["Authorization"] == "Key test-key"
    assert json.loads(call.body)["aspect_ratio"] == "9:16"


@responses.activate
def test_submit_with_webhook_query():
    responses.post(T2V, json={"request_id": "abc"})
    prov().submit(req(), webhook_url="https://example.com/hook?x=1")
    assert "fal_webhook=https%3A%2F%2Fexample.com%2Fhook%3Fx%3D1" in responses.calls[0].request.url


@responses.activate
def test_image_submit_goes_to_i2v_endpoint():
    responses.post(I2V, json={"request_id": "img1"})
    assert prov().submit(req(start_image=b"png")) == "img1"


@responses.activate
@pytest.mark.parametrize("status, body, exc", [
    (401, {"detail": "Invalid key"}, AuthenticationError),
    (403, {"detail": "forbidden"}, AuthenticationError),
    (402, {"detail": "payment required"}, InsufficientFundsError),
    (403, {"detail": "User is locked. Reason: Exhausted balance."}, InsufficientFundsError),
    (422, {"detail": [{"msg": "prompt about work-life balance is too long"}]}, ProviderError),
    (422, {"detail": [{"msg": "content flagged by safety checker"}]}, ContentRejectedError),
    (422, {"detail": [{"msg": "duration out of range"}]}, ProviderError),
    (429, {"detail": "rate limited"}, TransientProviderError),
    (503, {"detail": "busy"}, TransientProviderError),
])
def test_submit_error_mapping(status, body, exc):
    responses.post(T2V, json=body, status=status)
    with pytest.raises(exc) as e:
        prov().submit(req())
    assert e.value.status_code == status


@responses.activate
def test_submit_network_error_is_transient_without_status():
    responses.post(T2V, body=requests.ConnectionError("reset"))
    with pytest.raises(TransientProviderError) as e:
        prov().submit(req())
    assert e.value.status_code is None


@responses.activate
def test_submit_without_request_id():
    responses.post(T2V, json={"oops": 1})
    with pytest.raises(ProviderError, match="request_id"):
        prov().submit(req())


@responses.activate
def test_poll_states_and_result_use_owner_app_path():
    responses.post(I2V, json={"request_id": "r1"})
    responses.get(f"{APP}/r1/status", json={"status": "IN_QUEUE", "queue_position": 3})
    responses.get(f"{APP}/r1/status", json={"status": "IN_PROGRESS"})
    responses.get(f"{APP}/r1/status", json={"status": "COMPLETED"})
    responses.get(f"{APP}/r1", json={"video": {"url": "https://v3.fal.media/files/x/clip.mp4"}})
    p = prov()
    p.submit(req(start_image=b"png"))
    j1 = p.poll("r1")
    assert j1.status == QUEUED and j1.queue_position == 3
    assert p.poll("r1").status == RUNNING
    j3 = p.poll("r1")
    assert j3.status == SUCCEEDED and j3.video_url.endswith("clip.mp4")
    assert all("/image-to-video/requests" not in c.request.url for c in responses.calls)


@responses.activate
def test_poll_completed_with_error_field():
    responses.get(f"{APP}/r2/status", json={"status": "COMPLETED", "error": "Internal error"})
    assert prov().poll("r2").status == FAILED


@responses.activate
def test_result_422_is_a_failed_job_not_an_exception():
    responses.get(f"{APP}/r3/status", json={"status": "COMPLETED"})
    responses.get(f"{APP}/r3", json={"detail": [{"msg": "flagged as unsafe"}]}, status=422)
    j = prov().poll("r3")
    assert j.status == FAILED and "unsafe" in j.error


@responses.activate
def test_result_without_video_url():
    responses.get(f"{APP}/r4/status", json={"status": "COMPLETED"})
    responses.get(f"{APP}/r4", json={"video": {}})
    assert prov().poll("r4").status == FAILED


@responses.activate
def test_unexpected_status_raises():
    responses.get(f"{APP}/r5/status", json={"status": "WEIRD"})
    with pytest.raises(ProviderError):
        prov().poll("r5")


@responses.activate
def test_remember_restores_endpoint_after_restart():
    responses.get(f"{QUEUE_BASE}/fal-ai/pixverse/requests/r6/status", json={"status": "IN_PROGRESS"})
    p = prov(model="pixverse-v6")
    p.remember("r6", "fal-ai/pixverse/v6/image-to-video")
    assert p.poll("r6").status == RUNNING


@responses.activate
def test_download_bytes_and_errors():
    responses.get("https://v3.fal.media/files/x/clip.mp4", body=b"mp4bytes")
    p = prov()
    assert p.download(VideoJob("r", SUCCEEDED, video_url="https://v3.fal.media/files/x/clip.mp4")) == b"mp4bytes"
    responses.get("https://v3.fal.media/files/x/empty.mp4", body=b"")
    with pytest.raises(TransientProviderError):
        p.download(VideoJob("r", SUCCEEDED, video_url="https://v3.fal.media/files/x/empty.mp4"))
    with pytest.raises(ProviderError):
        p.download(VideoJob("r", SUCCEEDED))


def test_download_data_uri():
    url = "data:video/mp4;base64," + base64.b64encode(b"tiny").decode()
    assert prov().download(VideoJob("r", SUCCEEDED, video_url=url)) == b"tiny"


def test_model_table_sources_recorded():
    for m in MODELS.values():
        assert "read 2026-11-21" in m.source and m.price_per_second
