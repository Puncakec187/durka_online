"""Local read-only recognition for the portrait profile and table."""

import io
from functools import lru_cache

import table_view

try:
    from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat
except ImportError:
    Image = None


def _fraction(im, box, matches):
    area = im.crop(box)
    pixels = area.get_flattened_data() if hasattr(area, "get_flattened_data") else area.getdata()
    return sum(matches(*p) for p in pixels) / (area.width * area.height)


def _phase(im):
    def felt(r, g, b):
        blue = b - r > 34 and b - g > 10 and g - r > 15 and g > 75 and b < 228
        green = g - r > 55 and b - r > 30 and g - b > 10 and 75 < g < 212
        return blue or green

    def light(r, g, b):
        return min(r, g, b) > 215

    def dark(r, g, b):
        return max(r, g, b) < 75

    def yellow(r, g, b):
        return r > 161 and g > 159 and min(r, g) - b > 45

    def gold(r, g, b):
        return r > 190 and g > 122 and r - b > 70 and r > g

    def note(r, g, b):
        return g > 150 and g - b > 35 and g > r

    def selected(r, g, b):
        return r > 165 and r - max(g,b) > 68

    # Fixed landmarks only. Exclude the name field and avatar from classification.
    if (_fraction(im, (12, 99, 66, 136), felt) > .84
            and _fraction(im, (102, 100, 114, 120), light) > .10
            and _fraction(im, (68, 119, 145, 140), light) > .06
            and _fraction(im, (78, 201, 138, 248), felt) > .68
            and _fraction(im, (170, 29, 188, 47), gold) > .35
            and _fraction(im, (171, 59, 187, 77), note) > .36
            and _fraction(im, (5, 405, 47, 434), dark) > .12
            and _fraction(im, (82, 407, 112, 434), light) > .65):
        return "profile"
    if (_fraction(im, (5, 1, 55, 24), light) > .86
            and _fraction(im, (185, 34, 199, 51), note) > .30
            and _fraction(im, (30, 94, 185, 108), felt) > .79
            and _fraction(im, (89, 110, 125, 123), light) > .055
            and _fraction(im, (72, 221, 142, 236), light) > .05
            and _fraction(im, (176, 405, 202, 432), selected) > .32):
        return "setup"
    if (_fraction(im, (5, 25, 211, 90), felt) > .86
            and _fraction(im, (38, 101, 178, 121), light) > .08
            and _fraction(im, (45, 305, 193, 325), light) > .08
            and _fraction(im, (45, 362, 171, 374), yellow) > .035
            and _fraction(im, (68, 396, 148, 416), light) > .08):
        return "registration"
    return "unknown"


def _normalize(mask):
    return mask.crop(mask.getbbox()).resize((18, 30), Image.Resampling.BOX)


@lru_cache(maxsize=1)
def _templates():
    # Build reference digits from local fonts. No game images or private data.
    fonts = []
    for name in ("arial.ttf", "segoeui.ttf", "calibri.ttf", "DejaVuSans.ttf"):
        try:
            fonts.append(ImageFont.truetype(name, 90))
        except OSError:
            pass
    if not fonts:
        try:
            fonts.append(ImageFont.load_default(size=90))
        except TypeError:
            return []
    patterns = [[] for _ in range(10)]
    for digit, samples in enumerate(patterns):
        for font in fonts:
            mask = Image.new("L", (120, 140))
            ImageDraw.Draw(mask).text((5, 5), str(digit), fill=255, font=font)
            samples.append(_normalize(mask))
    return patterns


def _digit(mask):
    if not _templates():
        return None
    digit = _normalize(mask)
    scores = sorted(
        (min(ImageStat.Stat(ImageChops.difference(digit, ref)).mean[0] for ref in refs), n)
        for n, refs in enumerate(_templates())
    )
    (score, best), (other, _) = scores[:2]
    return best if score < 49 and other - score >= 8 else None


def _counter(im, y):
    # White header, right-aligned red digits, with a wider gap every three digits.
    coins = y == 191
    left = 430 if coins else 286
    row = im.crop((left, y - 48, 836, y + 48))
    r, g, b = row.split()
    mask = ImageChops.subtract(r, ImageChops.lighter(g, b)).point(lambda c: 255 if c > 91 else 0)
    columns = mask.getprojection()[0]
    starts = [i for i, v in enumerate(columns) if v and (i == 0 or not columns[i-1])]
    ends = [i+1 for i, v in enumerate(columns) if v and (i+1 == len(columns) or not columns[i+1])]
    # The upper row contains a separate red plus at x=483. Only skip it if
    # both arms span the icon and the four corners are empty.
    if coins and starts and 450 <= starts[0] + left <= 460 and 505 <= ends[0] + left <= 517:
        if not all(mask.getpixel((x-left, y0)) for x, y0 in
                   ((483, 25), (483, 70), (462, 48), (503, 48))):
            return None
        if any(mask.getpixel((x-left, y0)) for x in (462, 503) for y0 in (25, 70)):
            return None
        starts, ends = starts[1:], ends[1:]
    if not 1 <= len(starts) <= (6 if coins else 10):
        return None
    if left + starts[0] < (544 if coins else 290) or not 812 <= left + ends[-1] <= 825:
        return None
    digits = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        part = mask.crop((start, 0, end, mask.height))
        _, top, _, bottom = part.getbbox()
        if not (16 <= end - start <= 43 and 10 <= top <= 21 and 76 <= bottom <= 86):
            return None
        digit = _digit(part)
        if digit is None:
            return None
        if i:
            expected = 67 if (len(starts) - i) % 3 == 0 else 43
            if abs(end - ends[i-1] - expected) > 9:
                # A centred 1 has a much shorter right edge than its neighbours.
                # Only allow the exception for a recognised 1 on the same grid.
                spacing = (start + end - starts[i-1] - ends[i-1]) / 2
                if (digit != 1 and digits[-1] != "1") or abs(spacing - expected) > 5:
                    return None
        digits.append(str(digit))
    if len(digits) > 1 and digits[0] == "0":
        return None
    return int("".join(digits))


def profile_values(image):
    """Require both complete counters from the same normalized profile."""
    coins = _counter(image, 191)
    credits = _counter(image, 341)
    if coins is not None and credits is not None:
        return {"phase": "profile", "credits": credits, "coins": coins}
    return None


def analyze(data):
    """Return the public fields of one screen, never a previous result."""
    return decode(data)[1]


def decode(data, *, adapt=None):
    """Keep the one RGB decode available for local OCR and confirmation checks."""
    if Image is None:
        return None, {"phase": "unavailable"}
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG")) as source:
            if adapt is None and source.size != (1080, 2220):
                return None, {"phase": "unknown"}
            image = source.convert("RGB")
        if adapt is not None:
            image = adapt(image)
        if image.size != (1080, 2220):
            return None, {"phase": "unknown"}
        phase = _phase(image.resize((216, 444), Image.Resampling.BOX))
        if phase == "profile":
            return image, profile_values(image) or {"phase": phase}
        if phase == "unknown":
            result = table_view.read_live_table(image)
            if result:
                return image, result
        return image, {"phase": phase}
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None, {"phase": "unknown"}
