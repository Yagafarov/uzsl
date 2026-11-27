"""O'zbekcha (o', g', ʻ) matnni OpenCV oynasiga chizish uchun PIL yordamchisi."""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
]


def _font(size):
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def put_text(bgr, text, xy, size=28, color=(255, 255, 255), bg=(0, 0, 0)):
    img = Image.fromarray(bgr[:, :, ::-1])
    d = ImageDraw.Draw(img)
    f = _font(size)
    box = d.textbbox(xy, text, font=f)
    d.rectangle((box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4), fill=bg[::-1])
    d.text(xy, text, font=f, fill=color[::-1])
    return np.array(img)[:, :, ::-1].copy()
