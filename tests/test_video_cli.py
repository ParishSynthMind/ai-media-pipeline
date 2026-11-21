import json

import pytest
import yaml

from media_pipeline.cli import main
from media_pipeline.video import ffmpeg

needs_ffmpeg = pytest.mark.skipif(not ffmpeg.shutil.which("ffmpeg"), reason="ffmpeg not installed")


def test_estimate_mock(capsys):
    assert main(["video", "estimate", "examples/video-brief.yaml"]) == 0
    assert "worst case" in capsys.readouterr().out


def test_estimate_fal_needs_key(monkeypatch, capsys):
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("FAL_KEYCHAIN_SERVICE", raising=False)
    assert main(["video", "estimate", "examples/video-brief.yaml", "--provider", "fal"]) == 2
    assert "FAL_KEY" in capsys.readouterr().err


def test_estimate_fal_prices(monkeypatch, capsys):
    monkeypatch.setenv("FAL_KEY", "k")
    assert main(["video", "estimate", "examples/video-brief.yaml", "--provider", "fal"]) == 0
    assert "$0.2280" in capsys.readouterr().out


def test_bad_video_brief_exit_2(tmp_path, capsys):
    bad = tmp_path / "b.yaml"
    bad.write_text("title: x\n")
    assert main(["video", "estimate", str(bad)]) == 2
    assert "video brief has problems" in capsys.readouterr().err


def test_plan_offline_writes_a_runnable_brief(tmp_path, capsys):
    out = tmp_path / "planned.yaml"
    assert main(["video", "plan", "examples/video-brief.yaml", "--offline", "--out", str(out)]) == 0
    data = yaml.safe_load(out.read_text())
    assert len(data["shots"]) == 3 and data["aspect_ratio"] == "9:16"
    assert json.loads(out.with_suffix(".plan.json").read_text())["shots"]


def test_plan_needs_story_and_key(tmp_path, monkeypatch, capsys):
    nostory = tmp_path / "n.yaml"
    nostory.write_text(yaml.safe_dump({"title": "T", "brand": {"name": "B"}, "shots": [{"prompt": "p"}]}))
    assert main(["video", "plan", str(nostory), "--offline", "--out", str(tmp_path / "o.yaml")]) == 2
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_KEYCHAIN_SERVICE", raising=False)
    assert main(["video", "plan", "examples/video-brief.yaml", "--out", str(tmp_path / "o.yaml")]) == 2


def test_defects_only_on_mock(monkeypatch, capsys):
    monkeypatch.setenv("FAL_KEY", "k")
    assert main(["video", "run", "examples/video-brief.yaml", "--provider", "fal", "--max-cost", "0",
                 "--inject-video-defect", "drop:black"]) == 2


@needs_ffmpeg
def test_run_mock_end_to_end(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("HEARTBEAT_URL", raising=False)
    code = main(["video", "run", "examples/video-brief.yaml", "--max-cost", "0", "--out", str(tmp_path),
                 "--run-id", "v", "--stills-run", "docs/live-2026-11-04/ideogram", "--poll-interval", "0",
                 "--contact-sheet"])
    assert code == 0
    out = capsys.readouterr().out
    assert "completed" in out and "subtitles" in out
    assert (tmp_path / "v" / "frames_contact_sheet.png").exists()
    m = json.loads((tmp_path / "v" / "manifest.json").read_text())
    assert m["shots"][0]["mode"] == "image-to-video" and m["outputs"]["video_probe"]["height"] == 1280


@needs_ffmpeg
def test_run_with_defect_exits_1(tmp_path, capsys):
    code = main(["video", "run", "examples/video-brief.yaml", "--max-cost", "0", "--out", str(tmp_path),
                 "--run-id", "d", "--stills-run", "docs/live-2026-11-04/ideogram", "--poll-interval", "0",
                 "--inject-video-defect", "drop:black", "--max-attempts", "1"])
    assert code == 1 and "partial" in capsys.readouterr().out


def test_run_qa_needs_key(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_KEYCHAIN_SERVICE", raising=False)
    assert main(["video", "run", "examples/video-brief.yaml", "--max-cost", "0", "--qa"]) == 2


def test_keychain_service_names(monkeypatch):
    import subprocess

    from media_pipeline import secrets

    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd[cmd.index("-s") + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout="secret-value\n", stderr="")

    monkeypatch.setattr(secrets.sys, "platform", "darwin")
    monkeypatch.setattr(secrets.subprocess, "run", fake_run)
    for name in ("FAL_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FAL_KEYCHAIN_SERVICE", "fal-api-key")
    monkeypatch.setenv("ANTHROPIC_KEYCHAIN_SERVICE", "anthropic-api-key")
    assert secrets.get_secret("FAL_KEY") == "secret-value"
    assert secrets.get_secret("ANTHROPIC_API_KEY") == "secret-value"
    assert seen == ["fal-api-key", "anthropic-api-key"]
