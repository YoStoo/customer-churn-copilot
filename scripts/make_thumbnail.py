"""Create the 1200x630 GitHub / LinkedIn thumbnail for Customer Churn Copilot."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "demo" / "thumbnail.png"
SCREENSHOT_PATH = ROOT / "demo" / "high_risk_demo.png"

WIDTH, HEIGHT = 1200, 630
NAVY = (15, 32, 56)
TEAL = (46, 196, 182)
WHITE = (248, 250, 252)
MUTED = (186, 198, 214)
CARD = (24, 46, 74)
HIGH = (232, 93, 93)


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(name, size=size)


def main() -> None:
    canvas = Image.new("RGB", (WIDTH, HEIGHT), NAVY)
    draw = ImageDraw.Draw(canvas)

    draw.rectangle((0, 0, 14, HEIGHT), fill=TEAL)
    draw.rectangle((0, HEIGHT - 10, WIDTH, HEIGHT), fill=TEAL)

    title_font = _font("/usr/share/fonts/truetype/macos/Inter-Bold.ttf", 42)
    subtitle_font = _font("/usr/share/fonts/truetype/macos/Inter-Medium.ttf", 22)
    body_font = _font("/usr/share/fonts/truetype/macos/Inter-Regular.ttf", 20)
    metric_font = _font("/usr/share/fonts/truetype/macos/Inter-Bold.ttf", 26)
    small_font = _font("/usr/share/fonts/truetype/macos/Inter-Medium.ttf", 16)
    footer_font = _font("/usr/share/fonts/truetype/macos/Inter-SemiBold.ttf", 22)

    draw.text((48, 46), "Customer Churn Copilot", font=title_font, fill=WHITE)
    draw.text((48, 108), "Plain English in. Model-backed", font=subtitle_font, fill=TEAL)
    draw.text((48, 136), "churn risk out.", font=subtitle_font, fill=TEAL)
    draw.text(
        (48, 180),
        "Describe a telecom customer and get a\nprobability, risk drivers, and a next step.",
        font=body_font,
        fill=MUTED,
    )

    metrics = [
        ("ROC-AUC", "0.8477"),
        ("F1 score", "0.6310"),
        ("Model", "XGBoost"),
    ]
    x = 48
    for label, value in metrics:
        draw.rounded_rectangle((x, 258, x + 156, 344), radius=14, fill=CARD)
        draw.text((x + 14, 270), label, font=small_font, fill=MUTED)
        draw.text((x + 14, 296), value, font=metric_font, fill=WHITE)
        x += 168

    draw.rounded_rectangle((48, 368, 540, 428), radius=14, fill=HIGH)
    draw.text((68, 384), "Demo: 78.6%  High risk", font=metric_font, fill=WHITE)

    draw.text((48, 548), "Built by Shervin Wilkinson", font=footer_font, fill=WHITE)
    draw.text((48, 582), "IBM Telco data   Claude copilot   Streamlit", font=small_font, fill=MUTED)

    screenshot = Image.open(SCREENSHOT_PATH).convert("RGB")
    # Keep the query box and the 78.6% High result, and drop the sidebar.
    cropped = screenshot.crop((310, 78, 1255, 575))
    shot_w, shot_h = 580, 420
    cropped = cropped.resize((shot_w, shot_h), Image.Resampling.LANCZOS)

    frame = Image.new("RGB", (shot_w + 16, shot_h + 16), (8, 18, 32))
    frame.paste(cropped, (8, 8))
    canvas.paste(frame, (588, 96))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT_PATH, format="PNG", optimize=True)
    print(f"Wrote {OUT_PATH} ({WIDTH}x{HEIGHT})")


if __name__ == "__main__":
    main()
