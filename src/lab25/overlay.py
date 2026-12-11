"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    xmin, ymin, xmax, ymax = box
    return [round(xmin * img_w / 1000), round(ymin * img_h / 1000),
            round(xmax * img_w / 1000), round(ymax * img_h / 1000)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    img_w, img_h = image.size
    draw = ImageDraw.Draw(image)
    line_width = max(3, round(min(img_w, img_h) / 200))
    font = ImageFont.load_default(size=max(12, round(min(img_w, img_h) / 40)))
    padding = 3

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        pixels = norm1000_to_pixels(box, img_w, img_h)
        # A normalized maximum of 1000 denotes the outer edge of the image.
        pixels = [min(img_w - 1, max(0, pixels[0])), min(img_h - 1, max(0, pixels[1])),
                  min(img_w - 1, max(0, pixels[2])), min(img_h - 1, max(0, pixels[3]))]
        draw.rectangle(pixels, outline=color, width=line_width)
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_w, label_h = right - left + 2 * padding, bottom - top + 2 * padding
        x = max(0, min(pixels[0], img_w - label_w))
        y = pixels[1] - label_h if pixels[1] >= label_h else pixels[1] + line_width
        y = max(0, min(y, img_h - label_h))
        draw.rectangle((x, y, x + label_w, y + label_h), fill="black")
        draw.text((x + padding - left, y + padding - top), label, fill=color, font=font)

    if caption:
        left, top, right, bottom = draw.multiline_textbbox((0, 0), caption, font=font)
        draw.rectangle((0, 0, right - left + 2 * padding, bottom - top + 2 * padding), fill="black")
        draw.multiline_text((padding - left, padding - top), caption, fill="white", font=font)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path
