"""Recognize only the single-button closed-table notice on a normalized screen."""

import re


def possible(im):
    if im is None or im.size != (1080, 2220):
        return False
    # The dimmed lobby has a bright, nearly full-width card at its centre.
    # Don't start OCR on a normal table, a row of playing cards or a profile.
    return (
        all(min(im.getpixel((x, 1110))[:3]) > 220 for x in (120, 970))
        and all(max(im.getpixel((x, 1110))[:3]) < 180 for x in (22, 1058))
        and min(im.getpixel((540, 1110))[:3]) > 215
    )


def closed_table_ok(im, ocr):
    """Match the whole message and the teal button, never a generic OK."""
    top = 826
    words = ocr(im.crop((0, top, 1080, 1390)))
    text = []
    button = None
    for word in words:
        s = word["s"].casefold().strip()
        x, y = word["x"], top + word["y"]
        w, h = word["w"], word["h"]
        cx, cy = x + w // 2, y + h // 2
        if not (85 < cx < 995 and 915 < cy < 1305):
            continue
        if 760 <= cx <= 960 and 1130 <= cy <= 1270 and re.fullmatch("[oо][kк]", s):
            if button is not None or not (20 <= w <= 140 and 12 <= h <= 90):
                return None
            ink = im.crop((x, y, x + w, y + h)).convert("RGB")
            colored = sum(
                count for count, (r, g, b) in ink.getcolors(w * h)
                if g > r + 35 and b > r + 23 and 65 < g < 210
            )
            if colored < w * h * 0.045:
                return None
            button = cx, cy
        elif 930 < cy < 1125:
            text.append(s)
        else:
            return None
    if " ".join(text).rstrip(".") == "игра была удалена или закончена":
        return button
    return None
