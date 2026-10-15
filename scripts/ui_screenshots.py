"""Screenshots of the main UI views for the README / interviews (Playwright + the installed Edge).

    tools/uitest/Scripts/python scripts/ui_screenshots.py [--front http://localhost:3300] [--job rooftop-ch1]

Needs the backend + frontend running with the demo loaded (POST /api/demo). Writes compressed JPEGs to
samples/screenshots/ui_*.jpg and fails on browser console errors.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples" / "screenshots"

VIEWS = [
    ("home", "/", None),
    ("timeline", "/jobs/{job}?tab=agents", None),
    ("quality_loop", "/jobs/{job}?tab=quality", None),
    ("cast", "/jobs/{job}?tab=cast", None),
    ("editor", "/jobs/{job}?tab=edit", None),
    ("reader", "/jobs/{job}?tab=read", None),
]


def save(png: bytes, name: str) -> Path:
    img = Image.open(io.BytesIO(png)).convert("RGB")
    img.thumbnail((1440, 2400))
    path = OUT / f"ui_{name}.jpg"
    img.save(path, "JPEG", quality=82, optimize=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--front", default="http://localhost:3300")
    parser.add_argument("--job", default="rooftop-ch1")
    parser.add_argument("--channel", default="msedge")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        for name, path, _ in VIEWS:
            page.goto(args.front + path.format(job=args.job), wait_until="networkidle")
            page.wait_for_timeout(2500)          # images + canvas
            full = name in ("home", "reader")
            if name == "quality_loop":
                # The first panel's attempts side by side (a full-page shot is too tall to read).
                card = page.get_by_text("Page 1 · Panel 1", exact=False).first
                if card.count():
                    card.scroll_into_view_if_needed()
                    page.mouse.wheel(0, -120)
                    page.wait_for_timeout(1000)
            print(save(page.screenshot(full_page=full), name))
        browser.close()
    if errors:
        print("console errors:", *errors[:10], sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
