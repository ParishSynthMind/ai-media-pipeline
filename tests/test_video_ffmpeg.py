import pytest

from media_pipeline.providers.mock_video import MockVideoProvider, parse_video_defects, render
from media_pipeline.providers.video import VideoRequest
from media_pipeline.video import ffmpeg
from media_pipeline.video.label import IPTC_AI_SOURCE, label_clip

pytestmark = pytest.mark.skipif(not ffmpeg.shutil.which("ffmpeg"), reason="ffmpeg not installed")


def clip(tmp_path, name="c.mp4", defect=None, **kw):
    base = dict(prompt="x", aspect_ratio="16:9", duration_seconds=2.0, resolution="480p")
    base.update(kw)
    return render(VideoRequest(**base), tmp_path / name, defect, ["#1F6F5C", "#F2B134"])


def test_probe_reads_a_real_clip(tmp_path):
    p = ffmpeg.probe(clip(tmp_path))
    assert p.codec == "h264" and p.width == 456 and p.height == 256
    assert p.duration == pytest.approx(2.0, abs=0.1) and not p.has_audio and p.fps == pytest.approx(12)


def test_probe_rejects_non_video(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ffmpeg.FFmpegError):
        ffmpeg.probe(bad)


def test_good_clip_passes(tmp_path):
    v = ffmpeg.verify_clip(clip(tmp_path), 2.0, "16:9")
    assert v.ok, v.problems
    assert v.black_seconds < 0.2 and v.frozen_seconds < 0.5


@pytest.mark.parametrize("defect, words", [
    ("black", "black"), ("frozen", "frozen"), ("short", "too short"), ("wrong_shape", "wrong shape"),
])
def test_defects_are_caught(tmp_path, defect, words):
    v = ffmpeg.verify_clip(clip(tmp_path, defect=defect, duration_seconds=3.0), 3.0, "16:9")
    assert not v.ok and any(words in p for p in v.problems), v.problems


def test_too_long_is_caught(tmp_path):
    v = ffmpeg.verify_clip(clip(tmp_path, duration_seconds=5.0), 2.0, "16:9")
    assert not v.ok and any("too long" in p for p in v.problems)


def test_unreadable_file_fails_verification(tmp_path):
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"\x00" * 100)
    v = ffmpeg.verify_clip(bad, 2.0, "16:9")
    assert not v.ok and v.problems[0].startswith("unreadable")


def test_extract_frames_one_per_second(tmp_path):
    frames = ffmpeg.extract_frames(clip(tmp_path, duration_seconds=3.0), tmp_path / "f")
    assert 3 <= len(frames) <= 4 and all(f.suffix == ".png" for f in frames)
    again = ffmpeg.extract_frames(clip(tmp_path, duration_seconds=2.0), tmp_path / "f")
    assert len(again) <= 3  # old frames are cleared first


def test_target_sizes_are_even():
    assert ffmpeg.target_size("16:9") == (1280, 720)
    assert ffmpeg.target_size("9:16") == (720, 1280)
    assert ffmpeg.target_size("1:1", 500) == (500, 500)


def test_stitch_pads_mixed_shapes_and_drops_audio(tmp_path):
    a = clip(tmp_path, "a.mp4")
    b = clip(tmp_path, "b.mp4", defect="wrong_shape")  # square into a 16:9 film: padded, not stretched
    out = ffmpeg.stitch([a, b], tmp_path / "out.mp4", "16:9", short_side=360, metadata={"title": "T"})
    p = ffmpeg.probe(out)
    assert (p.width, p.height) == (640, 360) and p.duration == pytest.approx(4.0, abs=0.2)
    assert not p.has_audio and p.tags.get("title") == "T"


def test_stitch_keep_audio_adds_silence_to_silent_clips(tmp_path):
    out = ffmpeg.stitch([clip(tmp_path)], tmp_path / "o.mp4", "16:9", short_side=360, keep_audio=True)
    assert ffmpeg.probe(out).has_audio


def test_stitch_nothing():
    with pytest.raises(ffmpeg.FFmpegError):
        ffmpeg.stitch([], "x.mp4", "16:9")


def test_label_clip_writes_tags_and_sidecar(tmp_path):
    import json

    res = label_clip(clip(tmp_path), tmp_path / "labelled.mp4", "fal", "minimax-h3-max-turbo", "Teaser", ["p1"])
    tags = ffmpeg.probe(res["video"]).tags
    assert tags["digital_source_type"] == IPTC_AI_SOURCE and tags["ai_generated"] == "true"
    assert "AI-generated" in tags["comment"]
    side = json.loads(res["sidecar"].read_text())
    assert side["ai_generated"] is True and side["model"] == "minimax-h3-max-turbo"
    assert len(side["sha256"]) == 64 and side["prompt_sha256"]


def test_image_to_video_mock_starts_on_the_still(tmp_path):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (640, 360), (242, 177, 52)).save(buf, format="PNG")
    path = clip(tmp_path, start_image=buf.getvalue())
    first = ffmpeg.extract_frames(path, tmp_path / "ff")[0]
    px = Image.open(first).convert("RGB").getpixel((10, 10))
    assert abs(px[0] - 242) < 20 and abs(px[1] - 177) < 20


def test_defect_spec_parsing():
    plan = parse_video_defects(["a:black", "b:fail@2"])
    assert plan[("a", None)] == "black" and plan[("b", 2)] == "fail"
    with pytest.raises(ValueError):
        parse_video_defects(["a:purple"])
    with pytest.raises(ValueError):
        parse_video_defects([":black"])


def test_mock_provider_queue_lifecycle():
    p = MockVideoProvider(polls_to_finish=3)
    jid = p.submit(VideoRequest(prompt="x", duration_seconds=1.0, shot_id="s"))
    assert [p.poll(jid).status for _ in range(3)] == ["queued", "running", "succeeded"]
    assert p.poll("nope").status == "failed"
