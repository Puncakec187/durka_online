import numpy as np
from PIL import Image

RANKS = "6789TJQKA"
SUITS = "CDHS"
CARDS = tuple(r + s for r in RANKS for s in SUITS)


def corner(image, x, y, zone):
    # trace positions use the 486-wide logical canvas.
    unit = image.width / 486
    s = 2 if zone == "fan" else 1
    box = tuple(round(v * unit) for v in (x - 8 * s, y - 4 * s, x + 24 * s, y + 68 * s))
    rgb = np.asarray(image.crop(box).convert("RGB"), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    red = (r > 145) & (g < 160) & (r - g > 60) & (b < 170)
    black = (rgb.max(2) < 148) & (b - r < 33) & (r - b < 32)
    return np.stack(
        [
            np.asarray(
                Image.fromarray(m.astype(np.uint8) * 255).resize(
                    (32, 72), Image.Resampling.BILINEAR
                )
            )
            for m in (black, red)
        ]
    )
