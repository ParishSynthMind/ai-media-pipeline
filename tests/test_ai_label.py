"""AI-generated label (EU AI Act Art. 50): machine-readable metadata in every final file, on by default."""
import io
import json

from PIL import Image

from media_pipeline.cli import main
from media_pipeline.postprocess import EXIF_IMAGE_DESCRIPTION, IPTC_AI_SOURCE, export_asset


def png(w, h):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (31, 111, 92)).save(buf, format="PNG")
    return buf.getvalue()


def test_webp_and_png_carry_the_label_by_default(tmp_path):
    files = export_asset(png(400, 400), [(200, 200)], tmp_path, "x", also_png=True, generator="ideogram")
    webp, pngf = files
    assert webp["ai_label"] and pngf["ai_label"]
    with Image.open(webp["path"]) as im:
        assert IPTC_AI_SOURCE.encode() in (im.info.get("xmp") or b"")
        assert im.getexif()[EXIF_IMAGE_DESCRIPTION] == "AI-generated image (made with ideogram)"
    with Image.open(pngf["path"]) as im:
        assert im.text["AI-Generated"] == "true"
        assert "AI-generated image" in im.text["Comment"]
        assert IPTC_AI_SOURCE in im.text["XML:com.adobe.xmp"]


def test_label_can_be_switched_off(tmp_path):
    files = export_asset(png(400, 400), [(200, 200)], tmp_path, "x", also_png=True, ai_label=False)
    with Image.open(files[0]["path"]) as im:
        assert not im.info.get("xmp") and EXIF_IMAGE_DESCRIPTION not in im.getexif()
    with Image.open(files[1]["path"]) as im:
        assert "AI-Generated" not in im.text


def test_cli_run_labels_outputs_and_records_it(tmp_path):
    code = main(["run", "examples/brief.yaml", "--provider", "mock", "--no-qa", "--max-cost", "0",
                 "--png", "--out", str(tmp_path), "--run-id", "r1"])
    assert code == 0
    manifest = json.loads((tmp_path / "r1" / "manifest.json").read_text())
    assert manifest["settings"]["ai_label"] is True
    finals = list((tmp_path / "r1" / "final").iterdir())
    assert finals
    for f in finals:
        with Image.open(f) as im:
            meta = im.text["XML:com.adobe.xmp"] if f.suffix == ".png" else im.info["xmp"].decode()
            assert IPTC_AI_SOURCE in meta and "mock" in meta, f.name


def test_cli_no_ai_label(tmp_path):
    assert main(["run", "examples/brief.yaml", "--provider", "mock", "--no-qa", "--max-cost", "0",
                 "--out", str(tmp_path), "--run-id", "r2", "--no-ai-label"]) == 0
    manifest = json.loads((tmp_path / "r2" / "manifest.json").read_text())
    assert manifest["settings"]["ai_label"] is False
    for f in (tmp_path / "r2" / "final").iterdir():
        with Image.open(f) as im:
            assert not im.info.get("xmp")
