"""Frames contact sheet for a video run: first, middle and last frame of every attempt, with its result."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from ..providers.mock import load_font

THUMB_H = 220
PAD = 16
GREEN, RED, GREY = (34, 139, 34), (200, 40, 40), (110, 110, 110)


def make_video_contact_sheet(run_dir, out_path=None) -> Path:
    run_dir = Path(run_dir)
    m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for s in m["shots"]:
        for a in s["attempts"]:
            frames = [run_dir / f for f in a.get("frames") or []]
            pick = [frames[0], frames[len(frames) // 2], frames[-1]] if len(frames) >= 3 else frames
            rows.append((s, a, pick))
    font, small = load_font(20), load_font(15)
    thumbs = []
    for _s, _a, pick in rows:
        ims = [ImageOps.contain(Image.open(p).convert("RGB"), (THUMB_H * 2, THUMB_H)) for p in pick]
        thumbs.append(ims)
    width = max([PAD + sum(i.size[0] + PAD for i in ims) for ims in thumbs] + [900]) + 360
    height = 80 + sum(THUMB_H + 2 * PAD for _ in rows) + PAD
    sheet = Image.new("RGB", (width, max(height, 160)), (250, 250, 248))
    d = ImageDraw.Draw(sheet)
    t = m.get("totals", {})
    d.text((PAD, PAD), f"{m.get('title')}  |  {m.get('provider')} {m.get('model')}  |  {m.get('status')}  |  "
                       f"${t.get('total_cost_usd', 0):.4f}", fill=(20, 20, 20), font=font)
    y = 70
    for (s, a, _pick), ims in zip(rows, thumbs):
        x = PAD
        for im in ims:
            sheet.paste(im, (x, y))
            x += im.size[0] + PAD
        ok = a.get("accepted")
        colour = GREEN if ok else (GREY if a.get("reused") else RED)
        label = "ACCEPTED" if ok else ("REUSED" if a.get("reused") else "REJECTED")
        d.text((x + 10, y), f"{s['shot_id']} attempt {a['attempt']}: {label}", fill=colour, font=font)
        why = a.get("error") or "; ".join((a.get("qa") or {}).get("reasons") or []) or ""
        vp = (a.get("verification") or {}).get("probe") or {}
        info = (f"{vp.get('width', '?')}x{vp.get('height', '?')}, {vp.get('duration', '?')}s, "
                f"${a.get('cost_usd', 0):.4f}")
        d.text((x + 10, y + 30), info, fill=(60, 60, 60), font=small)
        for i, line in enumerate(textwrap.wrap(why, 44)[:6]):
            d.text((x + 10, y + 56 + i * 20), line, fill=(60, 60, 60), font=small)
        y += THUMB_H + 2 * PAD
    out = Path(out_path) if out_path else run_dir / "frames_contact_sheet.png"
    sheet.save(out)
    return out
