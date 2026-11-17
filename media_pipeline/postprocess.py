"""Resize to each target size, export WebP (and PNG), optionally watermark, and label as AI-generated.

The AI label (on by default) is machine-readable metadata written into every final file:
- XMP with the IPTC "Digital Source Type" set to trainedAlgorithmicMedia (the IPTC term for
  media made by a generative AI model), in WebP and PNG,
- EXIF ImageDescription in WebP, and PNG text chunks ("AI-Generated", "Comment").
Re-encoding with Pillow drops whatever metadata the provider embedded, so this label is what the
final files carry. It is metadata only: a re-save or a platform that strips metadata removes it.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageDraw, ImageOps
from PIL.PngImagePlugin import PngInfo

from .providers.mock import load_font


def open_image(image_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(image_bytes))
    img.load()
    return img.convert("RGB")


def fit(img: Image.Image, size: Tuple[int, int]) -> Image.Image:
    """Scale and centre-crop to exactly `size` (no stretching, no letterboxing)."""
    return ImageOps.fit(img, size, method=Image.LANCZOS, centering=(0.5, 0.5))


def watermark(img: Image.Image, text: str, opacity: int = 110) -> Image.Image:
    """Small semi-transparent text in the bottom-right corner."""
    base = img.convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    font = load_font(max(10, base.size[0] // 40))
    box = d.textbbox((0, 0), text, font=font)
    tw, th = box[2] - box[0], box[3] - box[1]
    margin = max(6, base.size[0] // 60)
    x, y = base.size[0] - tw - margin - box[0], base.size[1] - th - margin - box[1]
    d.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0, opacity))
    d.text((x, y), text, font=font, fill=(255, 255, 255, opacity))
    return Image.alpha_composite(base, layer).convert("RGB")


IPTC_AI_SOURCE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
EXIF_IMAGE_DESCRIPTION = 0x010E


def ai_label_text(generator: str = "") -> str:
    return "AI-generated image" + (f" (made with {generator})" if generator else "")


def ai_xmp(generator: str = "") -> bytes:
    """A minimal XMP packet: IPTC DigitalSourceType = trainedAlgorithmicMedia, plus a description."""
    from xml.sax.saxutils import escape

    desc = escape(ai_label_text(generator))
    return (
        '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"'
        ' xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f'<Iptc4xmpExt:DigitalSourceType>{IPTC_AI_SOURCE}</Iptc4xmpExt:DigitalSourceType>'
        f'<dc:description><rdf:Alt><rdf:li xml:lang="x-default">{desc}</rdf:li></rdf:Alt></dc:description>'
        '</rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def export_asset(image_bytes: bytes, sizes: List[Tuple[int, int]], out_dir: Path, stem: str,
                 watermark_text: Optional[str] = None, webp_quality: int = 85,
                 also_png: bool = False, ai_label: bool = True, generator: str = "") -> List[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = open_image(image_bytes)
    webp_meta, png_meta = {}, {}
    if ai_label:
        xmp = ai_xmp(generator)
        exif = Image.Exif()
        exif[EXIF_IMAGE_DESCRIPTION] = ai_label_text(generator)
        webp_meta = {"xmp": xmp, "exif": exif.tobytes()}
        info = PngInfo()
        info.add_text("AI-Generated", "true")
        info.add_text("Comment", ai_label_text(generator))
        info.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8"))
        png_meta = {"pnginfo": info}
    files = []
    for w, h in sizes:
        img = fit(src, (w, h))
        if watermark_text:
            img = watermark(img, watermark_text)
        path = out_dir / f"{stem}_{w}x{h}.webp"
        img.save(path, format="WEBP", quality=webp_quality, method=6, **webp_meta)
        files.append({"path": str(path), "width": w, "height": h, "format": "webp",
                      "bytes": path.stat().st_size, "ai_label": ai_label})
        if also_png:
            p2 = out_dir / f"{stem}_{w}x{h}.png"
            img.save(p2, format="PNG", optimize=True, **png_meta)
            files.append({"path": str(p2), "width": w, "height": h, "format": "png",
                          "bytes": p2.stat().st_size, "ai_label": ai_label})
    return files
