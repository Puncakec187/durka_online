"""Local, lossy replay masks. No RGB screenshot, metadata or player regions."""

import io

from PIL import Image

import table_view as tv

SIZE = (1080, 2220)
MAX_BYTES = 2_000_000
FOOTER = 899
FELT, FACE, RED = range(3)
PALETTE = [
    (80, 114, 148),
    (249, 249, 249),
    (235, 43, 46),
    (22, 23, 26),
    (100, 100, 100),
    (135, 135, 135),
    (161, 52, 52),
    (176, 52, 52),
    (195, 59, 59),
]


def _toolbar(mask, action):
    # Rebuild the public controls. Never copy the user avatar, balances or
    # nickname, even if they overlap the lower edges of the cards.
    mask[FOOTER:] = FACE
    mask[-1] = FELT
    for x in (318, 393, 455):
        mask[913:959, x : x + 12] = RED
    for x in {
        "take": (38, 64, 90, 116),
        "done": (38, 64, 90, 116),
        "pass": (38, 66, 94),
        "lead": (14, 45, 76, 107, 138, 169),
        "wait": (),
    }[action]:
        h = 40 if action == "take" and x >= 90 else 30
        mask[920 : 920 + h, x : x + 12] = RED


def _touching_deck(contour, rect, marks):
    """The exposed trump on the left can touch the first covered pile."""
    x, y, w, h = rect
    if not (
        x == 0
        and 180 < w <= 215
        and 155 <= h <= 220
        and 255 <= y + 171 <= 335
        and any(47 <= cx <= 103 and 0 <= cy - y - 171 <= 32 for cx, cy, _ in marks)
    ):
        return False
    # Validate the deck outside the 49:451 crop used by _piles. Never
    # accept a wide rectangular panel extending into the margin.
    # Measure only this connected component. The separate stock counter
    # above the trump can overlap the bounding rectangle of the first pair.
    margin = tv.np.zeros((h, 49), tv.np.uint8)
    tv.cv.drawContours(margin, [contour], -1, 255, tv.cv.FILLED, offset=(0, -y))
    left, top, width, height = tv.cv.boundingRect(margin)
    return (
        left == 0
        and width == 49
        and 350 <= top + y + 171 <= 400
        and 470 <= top + y + 171 + height <= 516
        and 80 <= height <= 155
    )


def _faces(frame, marks):
    """Keep connected card outlines, fill holes, discard loose text and icons."""
    cv, np = tv.cv, tv.np
    mask = np.zeros(frame.shape[:2], np.uint8)
    white = cv.inRange(frame, (201, 201, 201), (255, 255, 255))
    tv._remove_rim_flecks(white, FOOTER)
    for start, end in ((171, FOOTER - 205), (FOOTER - 205, FOOTER)):
        layer = cv.morphologyEx(
            white[start:end], cv.MORPH_CLOSE, np.ones((9, 9), np.uint8)
        )
        contours, _ = cv.findContours(layer, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv.boundingRect(contour)
            _, _, w, h = rect
            if w < 40 or h < 70 or cv.contourArea(contour) < 3400:
                continue
            if (
                start == 171
                and (w > 180 or h > 220)
                and not _touching_deck(contour, rect, marks)
            ):
                # Large panels and chat overlays are never valid piles.
                return None
            cv.drawContours(mask[start:end], [contour], -1, FACE, cv.FILLED)
    return mask


def _ink(out, rgb, x0, y0, x1, y1):
    """Quantise only a card corner. Preserve faint vs strong rank strokes."""
    cv = tv.cv
    ys = slice(round(y0 * 20 / 9), round(y1 * 20 / 9))
    xs = slice(round(x0 * 20 / 9), round(x1 * 20 / 9))
    tile = rgb[ys, xs]
    target = out[ys, xs]
    for limit, shade in ((154, 5), (120, 4), (77, 3)):
        hit = cv.inRange(tile, (0, 0, 0), (limit, limit, limit))
        target[hit != 0] = shade
    for limit, shade in ((149, 6), (166, 7), (183, 8), (214, RED)):
        hit = cv.inRange(tile, (limit, 0, 0), (255, limit - 60, limit - 60))
        target[hit != 0] = shade


def encode(image, state, *, diagnostics=None):
    """Return a palette PNG for a verified two-player table or None."""

    def reject(reason):
        if diagnostics is not None:
            diagnostics["mask_error"] = reason

    cv, np = tv.cv, tv.np
    if (
        cv is None
        or not isinstance(image, Image.Image)
        or image.size != SIZE
        or image.mode != "RGB"
        or state.get("phase") != "table"
        or state.get("action") not in ("lead", "done", "take", "pass", "wait")
        or not state.get("hand")
    ):
        return reject("layout")
    rgb = np.asarray(image)
    frame = cv.cvtColor(
        cv.resize(rgb, (486, 999), interpolation=cv.INTER_AREA), cv.COLOR_RGB2BGR
    )
    if tv._footer(frame) != FOOTER:
        return reject("footer")
    masks = tv._masks(frame)
    action = tv._button(masks[0], FOOTER)
    b, g, r = cv.split(frame[171 : FOOTER - 205, 72:414])
    if (
        action != state["action"]
        or (cv.subtract(cv.max(b, g), r) > 42).mean() < 0.24
        or (frame[907:989, :185].min(axis=2) > 172).mean() < 0.72
        or any(masks[0][907:981, x : x + 41].sum() < 70 for x in (301, 370, 438))
    ):
        return reject("toolbar_or_felt")
    corners = state.get("_corners")
    board = corners["board"] if corners is not None else tv._scan(masks, 170, 636, False)
    mask = _faces(frame, board)
    if mask is None:
        return reject("oversized_outline")
    fan = corners["fan"] if corners is not None else tv._read_hand(masks, FOOTER)
    if state.get("issue") in ("hand", "spacing") or state.get("faint_recheck"):
        # A dropped corner still needs a mask. Use the same looser threshold
        # as the stalled-hand retry, without copying the rest of the fan.
        contrast = tv._masks(frame, 20, 20, red_floor=145)
        fan = sorted(set(fan).union(tv._read_hand(contrast, FOOTER)))
    # A failed suit scan used to leave blank cards in the replay. Retain
    # just the quantised corners of a geometrically verified rank row.
    if state.get("issue") in ("hand", "spacing") or len(state["hand"]) > len(fan):
        top = FOOTER - 240
        slots = tv._rank_slots(tuple(m[top:FOOTER] for m in masks))
        if (
            8 <= len(slots) <= 13 and tv._aligned_ranks([p[:3] for p in slots])
        ) or tv._interrupted_fan(slots):
            fan = list(fan) + [
                (x, y + top, "??")
                for x, y, *_ in slots
                if not any(abs(x - u) <= 3 and abs(y + top - v) <= 4 for u, v, _ in fan)
            ]
    if not fan:
        return reject("fan")
    _toolbar(mask, action)
    out = cv.resize(mask, SIZE, interpolation=cv.INTER_NEAREST_EXACT)
    for marks, scale in ((board, 1), (fan, 2)):
        for x, y, _ in marks:
            if not (171 <= y <= 600 if scale == 1 else 659 <= y < 815):
                continue
            if mask[y : y + 52 * scale, x : x + 22 * scale].mean() < 0.40:
                continue
            _ink(
                out,
                rgb,
                max(0, x - 10 * scale),
                max(171, y - 10),
                min(486, x + 31 * scale),
                min(FOOTER - 5, y + 80 * scale),
            )
    # Only the small suit window under the deck or the large empty-stock icon.
    # Match the split-lobe check used by _read_trump. The mask still
    # contains only quantised strokes from the original tiny suit.
    red, black = (ink[325:540, :75] for ink in masks)
    for _, ink in tv._trump_regions(red, black):
        for _, x, y, w, h, _ in tv._parts(ink)[1]:
            if (
                (ink is red or ink is black)
                and 5 <= x <= 17
                and 50 <= w <= 66
                and 43 <= h <= 77
            ) or (10 <= x <= 19 and 15 <= w <= 23 and 14 <= h <= 22 and 40 < y < 150):
                _ink(out, rgb, x - 2, 325 + y - 2, x + w + 2, 325 + y + h + 2)
    img = Image.fromarray(out)
    img.putpalette(bytes(c for color in PALETTE for c in color))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    data = buf.getvalue()
    return data if len(data) <= MAX_BYTES else reject("size")


def decode(data):
    """Load bounded mask data, independent of the live automation."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Invalid snapshot size")
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as img:
            if img.size != SIZE or img.mode != "P" or img.is_animated:
                raise ValueError("Invalid snapshot format")
            return img.convert("RGB")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid snapshot") from exc
