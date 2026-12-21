"""Read the portrait table from pixels only. No account data, taps or strategy."""

from itertools import groupby, pairwise

from card_vision import runtime
from cards import RANKS, SUITS, beats, cover_suits, visible_moves

try:
    import cv2 as cv
    import numpy as np
except ImportError:
    cv = None


def _masks(f, red_margin=0, black_margin=0, *, red_floor=165):
    b, g, r = cv.split(f)
    red = (
        (g < 154 + red_margin)
        & (b < 170 + red_margin)
        & (r > red_floor)
        & (cv.subtract(r, g) > 66 - red_margin)
    )
    black = (
        (cv.max(cv.max(b, r), g) < 121 + black_margin)
        & (cv.subtract(b, r) < 34)
        & (cv.subtract(g, r) < 30)
    )
    return red.astype("uint8"), black.astype("uint8")


def _parts(mask):
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, 8)
    return labels, [(i, *map(int, s)) for i, s in enumerate(stats) if i and s[4] > 4]


def _blob(labels, part):
    i, x, y, w, h, _ = part
    return (labels[y : y + h, x : x + w] == i).astype("uint8")


def _features(patch, tilt):
    h = patch.shape[0]
    ys, xs = np.nonzero(patch)
    # Where the stem joins the top bar of Т or 7. Use the actual ink here:
    # the centre of a split club below it can skew the tilt estimate.
    bar = xs[ys < h * 0.14]
    stem = xs[(ys >= h * 0.14) & (ys < h * 0.24)]
    span = bar.max() - bar.min() + 1
    junction = (stem.mean() - bar.min() + 0.5) / span if span >= h * 0.15 else -1
    xs = xs - (ys - h / 2) * tilt
    left, right = np.percentile(xs, [1, 99])
    length = max(1, right - left + 1)
    # Width, ink density, mean horizontal position and number of strokes per band.
    out = [length / h]
    starts = (patch[:, 1:] > patch[:, :-1]).sum(1) + patch[:, 0]
    for j in range(5):
        a, b = round(h * j / 5), round(h * (j + 1) / 5)
        x = xs[(ys >= a) & (ys < b)]
        out.extend(
            (
                len(x) / (length * (b - a)),
                (x.mean() - left + 0.5) / length,
                starts[a:b].mean() / 2,
            )
        )
    out.append(junction)
    border = patch.argmax(1)
    edge = max(1, round(h * 0.05))
    ends = np.mean([border[:edge], border[-edge:]])
    center = (border[h // 6 : h // 3].mean() + border[-h // 3 : -h // 6].mean()) / 2
    out.append((ends - center) / length)
    mid = border[round(h * 0.42) : round(h * 0.56)]
    out.append((mid.max() - center) / length)
    return np.array(out)


def _ten_neighbour(labels, part, neighbour, scale):
    """Tilt can make the bounding boxes of 1 and 0 overlap horizontally."""
    _, x, y, w, h, area = part
    _, u, v, width, height, ink = neighbour
    gap = u - x - w
    if not (
        u > x
        and -6 * scale <= gap <= 4 * scale
        and abs(y - v) <= 3 * scale
        and u + width - x <= (46 if scale == 2 else 27)
    ):
        return False
    # In a crowded fan the next card's 1 can be within a few pixels of
    # this rank. The two digits of one 10 start much closer together.
    if scale == 2 and u - x > 0.36 * h:
        return False
    if gap >= -2 * scale:
        return True
    # Do not merge two neighbouring cards. A narrow first stem must be
    # followed by a closed zero of similar height with one long inner hole.
    if not (
        abs(h - height) <= 4 * scale
        and area < ink
        and w <= width
        and 0.13 * h <= u - x <= 0.38 * h
    ):
        return False
    inverse = 1 - np.pad(_blob(labels, neighbour), 1)
    holes = [p for p in _parts(inverse)[1] if p[1] and p[2]]
    return len(holes) == 1 and holes[0][4] >= 0.65 * height


def _symbols(mask, hand, *, isolated=False):
    labels, parts = _parts(mask)
    scale = 2 if hand else 1
    # VSPhone draws a 40–44 px corner on a 150 px high table card. The
    # original recording had shorter indices. The hand is scaled separately.
    max_height, max_width = (78, 44) if hand else (46, 26)
    marks = [
        p
        for p in parts
        if 30 * scale <= p[4] <= max_height and 4 * scale <= p[3] <= max_width
    ]
    suits = [
        p
        for p in parts
        if 13 * scale <= p[4] <= (46 if hand else 27)
        and (20 if isolated else 14 * scale) <= p[3] <= (46 if hand else 27)
    ]
    seen = set()
    for part in sorted(marks, key=lambda p: p[1]):
        i, x, y, w, h, _ = part
        if i in seen:
            continue
        next_mark = next(
            (p for p in marks if _ten_neighbour(labels, part, p, scale)),
            None,
        )
        if next_mark:
            w = next_mark[1] + next_mark[3] - x
            seen.add(next_mark[0])
        candidates = [
            p
            for p in suits
            if -1 * scale <= p[2] - y - h <= (14 if hand else 9)
            and abs(p[1] + p[3] / 2 - x - w / 2) < 10 * scale
        ]
        if candidates:
            s = min(candidates, key=lambda p: abs(p[1] + p[3] / 2 - x - w / 2))
            symbol = _blob(labels, s)
            cx, cy = s[1] + s[3] / 2, s[2] + s[4] / 2
        else:
            # Compression can disconnect a club's stem. Join only below the index.
            x0 = max(0, x + w // 2 - 20 * scale)
            patch = mask[y + h : y + h + 28 * scale, x0 : x + w // 2 + 20 * scale]
            if patch.shape[0] < 15 * scale:
                continue
            repaired, pieces = _parts(
                cv.morphologyEx(patch, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            )
            matches = [
                p
                for p in pieces
                if 14 * scale <= p[3] <= 23 * scale
                # The full stem of a table club can extend to 24–25 px.
                and 14 * scale <= p[4] <= (46 if hand else 25)
                and p[2] <= 7 * scale
                and abs(x0 + p[1] + p[3] / 2 - x - w / 2) < 10 * scale
            ]
            if len(matches) != 1:
                continue
            s = matches[0]
            symbol = _blob(repaired, s)
            cx, cy = x0 + s[1] + s[3] / 2, y + h + s[2] + s[4] / 2
        tilt = (cx - x - w / 2) / (cy - y - h / 2)
        rank = _blob(labels, part) if not next_mark else mask[y : y + h, x : x + w]
        yield (x, y, w, h), _features(rank, tilt), symbol, next_mark is not None


# Geometric measurements of Russian indices, not image templates.
# A = Т, J = В, Q = Д, K = К, T = 10.
def _rank(f, double):
    if double:
        return "T" if 0.37 < f[0] < 0.73 else "?"
    if not 0.16 < f[0] < 0.48:
        return "?"
    single = f[6] < 0.73 and f[12] < 0.73
    slope = f[5] - f[14]
    # A thin diagonal can fracture into two strokes after JPEG compression.
    if (
        f[16] >= 0.65
        and slope > 0.18
        and (single or (slope > 0.32 and f[0] < 0.28 and f[13] < 0.4))
    ):
        return "7"
    if single:
        return (
            "A"
            if 0.34 <= f[16] <= 0.62 and f[1] > 0.39 and f[13] < 0.51 and slope < 0.3
            else "?"
        )
    # К forks above and below its waist. A 6 has a single upper stroke.
    if f[3] >= 0.9 and f[8] < 0.42 and f[9] < 0.7 and f[14] > 0.51:
        return "K"
    if f[6] < 0.78 and f[5] < 0.41 and f[12] > 0.83:
        return "6"
    if f[12] < 0.78 and f[11] > 0.6 and f[6] > 0.83:
        return "9"
    if f[8] < 0.42 and f[9] < 0.8:
        return "K"
    # A tilted Russian Д can have a centred top. Its two stems extend
    # uninterrupted to the broad foot, with no crossbar in the middle.
    if (
        min(f[6], f[9], f[12]) >= 0.94
        and 0.24 < f[0] < 0.38
        and f[7] < 0.50
        and f[13] > f[7] + 0.115
        and f[15] < 0.93
    ):
        return "Q"
    if f[2] > 0.56 and f[5] > 0.55 and f[7] < 0.55 and f[13] > 0.4:
        return "Q"
    if f[6] >= 0.85 and f[12] >= 0.85 and f[7] > 0.45:
        if f[-1] + f[-2] > 0.17 and f[-1] > 0.065 and (f[1] < 0.64 or f[-1] > 0.11):
            return "8"
        if -0.09 < f[-1] < 0.11 and f[1] >= 0.50:
            return "J"
    return "?"


def _check_rank_shape(rank, patch, features):
    """Distinguish the printed Д, В, 8 and an isolated zero by their counters."""
    h, w = patch.shape
    if not 0.19 < features[0] < 0.42 or not 0.16 * h <= w <= 0.57 * h:
        return rank
    holes = [
        p for p in _parts(1 - np.pad(patch, 1))[1] if p[1] and p[2] and p[4] >= 0.20 * h
    ]
    margin = round(h * 0.09)
    if len(holes) == 1 and holes[0][4] >= 0.70 * h:
        # A queen has a continuous opening with a wide foot below it.
        # A lone zero from a fractured 10 has no foot and is not a jack.
        span = w - patch.argmax(1) - patch[:, ::-1].argmax(1)
        if (
            span[-margin - 1 :].max()
            >= 1.18 * np.median(span[2 * margin : -2 * margin])
            and min(features[6], features[9], features[12]) > 0.87
        ):
            return "Q"
        return "?" if rank in ("J", "8") else rank
    if len(holes) != 2 or not all(0.23 * h <= p[4] <= 0.49 * h for p in holes):
        return rank
    if rank == "J" and features[-1] < 0.06:
        return rank
    # Estimate the tilt of the left edge, independently of the suit below.
    # В has a straight stem, while the waist of 8 curves inwards.
    edge = patch.argmax(1)[margin:-margin]
    y = np.arange(len(edge)) - (len(edge) - 1) / 2
    deviation = np.abs(edge - edge.mean() - y * ((y @ edge) / (y @ y))).max() / h
    if deviation < 0.023 and features[-1] < 0.085 and features[-2] < 0.16:
        return "J"
    if deviation > 0.030 and features[-1] > 0.09:
        return "8"
    return rank


def _suit(blob, red):
    top, neck, center, lower, base = [a.mean() for a in np.array_split(blob, 5)]
    if not 0.35 <= blob.mean() <= 0.78:
        return "?"
    if red:
        if (top > 0.4 and neck > 0.75) or (
            top > 0.28 and neck > 0.90 and center > 0.70 and base < 0.26
        ):
            return "H"
        if top < 0.32 and center > 0.63 and base < 0.36:
            return "D"
    elif top < 0.22 and neck > 0.50 and center > 0.85 and lower > 0.55 and base < 0.37:
        return "S"
    elif top < 0.44 and (
        neck < 0.56
        or (neck < 0.62 and top > 0.25 and lower < 0.39)
        or (neck < 0.66 and top > 0.30 and lower < 0.35 and center > 0.85)
    ):
        return "C"
    elif neck >= 0.56 and top < 0.38 and center > 0.80:
        return "S"
    return "?"


def _board_black_suit(blob, suit):
    """Distinguish a round club crown from a tapering spade tip."""
    h, w = blob.shape
    if suit not in ("S", "C") or not 16 <= w <= 23:
        return suit
    # A single pixel can join the two lobes to the crown, moving them
    # into the second band of _suit. Measure from the top in units of
    # glyph width so a split stem cannot change the sampling positions.
    neck = round(w * 0.31)
    shoulder = round(w * 0.58)
    rows = blob.mean(axis=1)
    crown = rows[:neck]
    wings = rows[neck - 1 : shoulder + 1]
    if (
        suit == "S"
        and 1.04 * w <= h <= 1.35 * w
        and 0.16 <= rows[:2].mean() <= 0.35
        and 0.25 <= crown.mean() <= 0.42
        and crown.max() <= 0.46
        and np.diff(wings).max() >= 0.21
        and wings.max() >= 0.75
        and rows[-neck:].mean() < 0.40
    ):
        return "C"
    if (
        suit == "C"
        and 0.85 * w <= h <= w
        and rows[:2].mean() <= 0.13
        and crown.mean() < 0.24
        and wings[-1] >= 0.82
        and np.diff(wings).max() <= 0.18
        and np.diff(wings).min() >= -0.06
    ):
        return "S"
    return suit


def _trump_and_stock(frame, masks):
    normal = _read_trump(frame, masks[0][325:540, :75], masks[1][325:540, :75])
    if normal[0] != "?" or normal[1] is True:
        return normal
    # Compression can thin the small suit under the stock by one pixel.
    # Require two matching horizontal indicators. Reject conflicting suits.
    values = [
        _read_trump(frame, *_masks(frame[325:540, :75], red, black))
        for red, black in ((5, 15), (10, 20), (8, 25))
    ]
    matches = [v for v in values if v[0] != "?"]
    # A split club may give one clear reading and two horizontal outlines
    # with unreadable ink. Look for an independent second reading in that
    # case too, without overriding a disagreement or an empty deck.
    retry = not matches or (len(matches) == 1 and ("?", False) in values)
    if retry and not any(empty for _, empty in values):
        # If thresholding alone cannot reconnect the suit, smooth only the
        # deck corner. Do not infer the trump from the previous deal.
        for sigma in (0.9, 1.05):
            corner = cv.GaussianBlur(frame[325:540, :75], (5, 5), sigma)
            reading = _read_trump(frame, *_masks(corner, black_margin=20))
            if reading[0] != "?" or reading[1] is True:
                matches.append(reading)
    if (
        len(matches) >= 2
        and len(set(matches)) == 1
        and matches[0][0] != "?"
        and matches[0][1] is False
        and not any(empty for _, empty in values)
    ):
        return matches[0]
    return normal


def _trump_regions(red_mask, black_mask):
    """Use the same candidate shapes for live recognition and local replay."""
    yield True, red_mask
    yield False, black_mask
    # A compressed club can split into lobes on both axes.
    for shape in ((1, 3), (3, 3)):
        yield (
            False,
            cv.morphologyEx(black_mask, cv.MORPH_CLOSE, np.ones(shape, np.uint8)),
        )


def _read_trump(frame, red_mask, black_mask):
    # A horizontal indicator under the deck, then a large upright suit.
    # The stock is higher on a short portrait display. The masks start at 325.
    top = min(40, max(0, round(len(frame) * 0.37) - 325))
    for red, region in _trump_regions(red_mask, black_mask):
        labs, items = _parts(region)
        for part in items:
            _, x, y, w, h, _ = part
            if 5 <= x <= 17 and 50 <= w <= 66 and 43 <= h <= 70:
                return _suit(_blob(labs, part), red), True
            # The upright spade has a longer stem than the other large
            # indicators (59 x 74 on VSPhone). Require the spade shape too.
            if (
                not red
                and 5 <= x <= 17
                and 54 <= w <= 64
                and 71 <= h <= 77
                and _suit(_blob(labs, part), False) == "S"
            ):
                return "S", True
        for part in items:
            _, x, y, w, h, _ = part
            if 10 <= x <= 19 and 15 <= w <= 23 and 14 <= h <= 22 and top < y < 150:
                if frame[y + 325 : y + 325 + 46, 26:59].min(axis=2).mean() < 150:
                    continue
                a = np.pad(_blob(labs, part), 6)
                matrix = cv.getRotationMatrix2D(
                    (a.shape[1] / 2, a.shape[0] / 2), 105, 1
                )
                a = cv.warpAffine(a, matrix, a.shape[::-1], flags=cv.INTER_NEAREST)
                u, v, b, d = cv.boundingRect(a)
                return _suit(a[v : v + d, u : u + b], red), False
    return "?", None


def _button(mask, footer):
    # Use red text in the lower left, excluding the time ring on the avatar.
    region = mask[footer + 5 : footer + 94, :196]
    ink = [p for p in _parts(region)[1] if 17 <= p[4] <= 49 and p[5] > 45]
    if not ink:
        return "wait"
    x = min(p[1] for p in ink)
    w = max(p[1] + p[3] for p in ink) - x
    n = len(ink)
    if 151 <= w <= 191 and 5 <= n <= 7:
        return "lead"
    if 66 <= w <= 84 and n == 3:
        return "pass"
    if 87 <= w < 106 and n == 5:
        # A JPEG gap can split the и in Бито. Repair only that narrow pair,
        # never infer Беру or Готов from a damaged label.
        first, left, right, third, last = sorted(ink, key=lambda p: p[1])
        if (
            6 <= left[3] <= 12
            and 6 <= right[3] <= 12
            and abs(right[1] - left[1] - left[3]) <= 2
            and abs(left[2] - right[2]) <= 3
            and min(first[3], third[3], last[3]) >= 15
        ):
            ends = [p[2] + p[4] for p in (first, left, third, last)]
            if max(ends) - min(ends) <= 4 and abs(ends[1] - right[2] - right[4]) <= 4:
                return "done"
    if 87 <= w <= 106 and n == 4:
        # Both words start with Б. The last two letters of Беру (р, у)
        # descend below the baseline, while all four in Бито end together.
        ends = [p[2] + p[4] for p in sorted(ink, key=lambda p: p[1])]
        if max(ends) - min(ends) <= 3:
            return "done"
        if abs(ends[0] - ends[1]) <= 3 and min(ends[2:]) - max(ends[:2]) >= 5:
            return "take"
        return "unknown"
    if 106 <= w <= 130 and n == 5:
        return "ready"
    return "unknown"


def _scan(masks, start, end, hand, *, ink=None, widths=None, isolated=False):
    cards = []
    for i, mask in enumerate(masks):
        for (x, y, w, h), f, suit, dbl in _symbols(
            mask[start:end], hand, isolated=isolated
        ):
            if (hand and y > 82) or (not hand and not 47 <= x <= 430):
                continue
            rank = _rank(f, dbl)
            if not dbl and rank in ("J", "Q", "8", "?") and min(f[6], f[12]) >= 0.8:
                rank = _check_rank_shape(
                    rank, mask[start + y : start + y + h, x : x + w], f
                )
            label = _suit(suit, i == 0)
            if not hand and i == 1:
                label = _board_black_suit(suit, label)
            code = rank + label
            if ink is not None and code[1] == "?":
                # The rank and the small suit glyph came from the same colour mask.
                ink[(x, start + y)] = "DH" if i == 0 else "CS"
            cards.append((x, start + y, code))
            if widths is not None:
                widths[cards[-1]] = w
    return sorted(cards)


def _fan_consensus(best, readings):
    """Reject one low speck only when two scales agree on the entire fan."""
    if (
        len(best) < 5
        or [c for _, _, c in best if "?" in c] != ["??"]
        or _spacing_ok(best)
        or not _extra_index(best)
    ):
        return best
    corners = {c: (x, y) for x, y, c in best if c != "??"}
    if len(corners) != len(best) - 1:
        return best
    agreed = []
    for read in readings:
        if read is best:
            continue
        # A second sighting of the unknown or any contradicting symbol
        # vetoes removal, even if it came from a partial read.
        for x, y, c in read:
            if c not in corners:
                return best
            u, v = corners[c]
            if abs(x - u) > 4 or abs(y - v) > 4:
                return best
        if [c for _, _, c in read] == list(corners) and _spacing_ok(read):
            agreed.append(read)
    # Return one whole scan, never combine coordinates from different scales.
    return agreed[0] if len(agreed) >= 2 else best


def _read_hand(masks, footer, *, widths=None):
    """Keep the original scale when it works. The phone can show larger indices."""
    best = _scan(masks, footer - 201, footer, True, widths=widths)
    if len(best) >= 6 and all("?" not in c for _, _, c in best):
        return best
    readings = [best]
    top = footer - 240
    # With five cards the outer index is tilted. A single resize can split
    # the club stem on the last card or lose its neighbour. Compare whole
    # hands at nearby scales, never splice indices across different scans.
    for scale in (0.87, 0.80, 0.92, 0.84):
        layers = tuple(
            cv.resize(
                mask[top:footer],
                None,
                fx=scale,
                fy=scale,
                interpolation=cv.INTER_NEAREST,
            )
            for mask in masks
        )
        sizes = {}
        found = _scan(layers, 0, layers[0].shape[0], True, widths=sizes)
        if not found:
            continue
        enlarged = [(round(x / scale), top + round(y / scale), c) for x, y, c in found]
        readings.append(enlarged)
        measured = {
            point: sizes[raw] / scale
            for raw, point in zip(found, enlarged)
            if raw in sizes
        }
        if any(
            b[0] - a[0] < 32 for a, b in pairwise(enlarged)
        ) and not _regular_centers(enlarged, measured):
            continue

        def score(cards):
            return (sum("?" not in c for _, _, c in cards), len(cards))

        if score(enlarged) > score(best) and len(enlarged) >= len(best):
            best = enlarged
            if widths is not None:
                widths.clear()
                widths.update(measured)
    return _fan_consensus(best, readings)


def first_visible_card(image):
    """Locate a draggable card edge independently of the face on a 1080px VSPhone."""
    if image.size != (1080, 2220):
        return None
    strip = np.asarray(image.crop((0, 1640, 1080, 1940)).convert("RGB"))
    white = strip.min(axis=2) > 200
    ink = (strip.max(axis=2) < 121) | ((strip[:, :, 0] > 170) & (strip[:, :, 1] < 130))
    columns = np.flatnonzero(white.mean(0) > 0.53)
    if len(columns) < 180:
        return None
    left = int(columns[0])
    area = white[:, left : left + 106]
    if (
        area.shape[1] < 100
        or area.mean() < 0.52
        or ink[:, left : left + 106].mean() < 0.025
    ):
        return None
    return (left + 50, 1780)


def _remove_rim_flecks(white, footer):
    """Keep connected faces intact before closing gaps in patterned backs."""
    # Label the whole possible face including the corner left of the rim.
    # Otherwise the edge of a tilted card can look like isolated dots.
    strip = white[171 : footer - 205, 336:]
    _, labels, stats, _ = cv.connectedComponentsWithStats(strip, 8)
    rim = strip[:, 104:]
    rim[stats[labels[:, 104:], cv.CC_STAT_AREA] < 128] = 0


def _single_card(labels, part, *, max_length=164):
    """Measure the card along its own axes, including on a tilted table."""
    contour = cv.findNonZero(_blob(labels, part))
    short, long = sorted(cv.minAreaRect(contour)[1])
    return (
        70 <= short <= 99
        and 115 <= long <= max_length
        and 1.48 <= long / short <= 1.89
        and cv.contourArea(cv.convexHull(contour)) >= short * long * 0.92
    )


def _left_edge_single(white, rect, marks):
    """Recheck a face clipped by the trump exclusion before closing the mask."""
    x, y, w, h = rect
    if x > 75 or y >= 516 or y + h <= 391:
        return None
    # The gap to the trump can be just one pixel. Closing it joins both
    # faces. Keep the whole height so a low cover cannot get cropped away.
    labels, parts = _parts(white[171:636, :205])
    for part in parts:
        _, left, top, width, height, area = part
        top += 171
        if not (
            area >= 3700
            and 45 <= left < 75
            and left <= x + 2
            and abs(top - y) <= 3
            and abs(left + width - (x + w)) <= 3
            and abs(top + height - (y + h)) <= 3
            and _single_card(labels, part)
        ):
            continue
        # A separate white card must actually extend into the removed strip.
        if not np.any(labels[220:345, 49:75] == part[0]):
            continue
        inside = [
            m
            for m in marks
            if left - 3 <= m[0] < left + width and top - 3 <= m[1] < top + height
        ]
        if len(inside) == 1:
            cx, cy, _ = inside[0]
            if 3 <= cx - left <= 21 and 4 <= cy - top <= 25:
                return inside[0]
    return None


def _right_edge_single(
    white, rect, mark, *, history, trace, rim_singles=None, follow=None
):
    """Recheck the whole face, including the strip outside the table crop."""
    x, y, w, h = rect
    cx, cy, code = mark
    dx, dy = cx - x, cy - y
    if dx > 32 or dy > 32 or white.shape[1] <= x + 106:
        return False
    # A second card with an unreadable index often extends past column 451.
    # Inspect the connected face, ignoring disconnected decorations on the rim.
    pad = 6
    patch = white[y - pad : y + h + pad, x - pad :]
    joined = cv.morphologyEx(patch, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    labels, parts = _parts(joined)
    faces = [p for p in parts if p[5] >= 3700]
    if len(faces) != 1:
        return False
    face = faces[0]
    _, left, top, width, height, _ = face
    if trace is not None:
        trace[-1]["edge_size"] = [width, height]
    if abs(left - pad) > 4 or abs(top - pad) > 4:
        return False
    if _single_card(labels, face):
        return True
    # Keep borderline shapes as evidence only, never on a regular read.
    # Different filters can connect the same decoration to the lower or
    # right border. One read still has to reach BOTH borders.
    if (
        follow is not None
        and 87 <= w <= 104
        and 149 <= h <= 164
        and 3 <= dx <= 18
        and 6 <= dy <= 20
        and 0 <= patch.shape[1] - left - width <= pad
        and h - 1 <= height <= h + pad + 1
    ):
        follow.append(left + width == patch.shape[1] and height >= h + pad - 1)
        return True
    # A border decoration can join a card during morphological closing. Only
    # flag this on a second pass where the cropped face independently passed
    # the ordinary single-card test. Width alone cannot distinguish a cover.
    if (
        rim_singles is not None
        and left + width == patch.shape[1]
        and height >= h + pad - 1
        and 2 <= dx <= 19
        and 5 <= dy <= 20
    ):
        rim_singles.append(code)
        return True
    if not (
        86 <= w <= 104
        and 151 <= h <= 178
        and 4 <= dx <= 19
        and 5 <= dy <= 28
        and isinstance(code, str)
        and "?" not in code
    ):
        return False
    # Measure length along the card, not along the image. A slight tilt
    # increases the bounding box even for a normal single card.
    if dy <= 18 and _single_card(labels, face, max_length=171):
        return True
    # A low corner stays ambiguous until BoardMemory verifies the other pairs.
    return history and w <= 100 and width <= 106 and height <= 171


def _piles(
    white,
    marks,
    *,
    allow_overlap=False,
    trace=None,
    recheck_pairs=False,
    edge_defence=False,
    rim_singles=None,
    follow=None,
):
    # Detect physical piles independently from ranks to catch hidden/partial cards.
    layer = white[171:636, 49:451].copy()
    layer[220:345, :26] = 0  # truncation of the trump card on the left
    joined = cv.morphologyEx(layer, cv.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    piles = []
    counted = 0
    complete = True
    labels, parts = _parts(joined)
    for part in parts:
        _, x, y, w, h, n = part
        if n < 3700:
            continue
        x += 49
        y += 171
        visible = [
            (cx, cy, c)
            for cx, cy, c in marks
            if x - 3 <= cx < x + w and y - 3 <= cy < y + h
        ]
        # The trump mask may slice off the top-left index or make a lone
        # attack look like two overlapping cards. Verify only that contour.
        edge = x + w == 451
        single = not edge and len(visible) == 1 and _single_card(labels, part)
        restored = False
        if x <= 75 and len(visible) <= 1 and not single:
            mark = _left_edge_single(white, (x, y, w, h), marks)
            if mark is not None and (not visible or visible == [mark]):
                visible = [mark]
                restored = single = True
        counted += len(visible)
        if trace is not None:
            trace.append({"rect": [x, y, w, h], "marks": visible})
            if restored:
                trace[-1]["left_single"] = True
        if edge and len(visible) == 1:
            overlapping = not _right_edge_single(
                white,
                (x, y, w, h),
                visible[0],
                history=edge_defence,
                trace=trace,
                follow=follow,
                rim_singles=rim_singles
                if rim_singles is not None and _single_card(labels, part)
                else None,
            )
        else:
            overlapping = len(visible) == 1 and (
                visible[0][1] - y > 32
                or visible[0][0] - x > 32
                or not single
            )
        height_limit = 204 if (edge_defence or recheck_pairs) and edge and len(visible) == 2 else 199
        if (overlapping and not allow_overlap) or not (
            71 <= w <= 166 and 116 <= h <= height_limit and len(visible) in (1, 2)
        ):
            complete = False
        elif len(visible) == 2:
            (x1, y1, _), (x2, y2, _) = visible
            # A few pixels of tilt can move the lower corner across a
            # threshold. Extra tolerance is only used for a verified Done.
            slack = 4 if recheck_pairs else 0
            if not (
                12 <= x2 - x1 <= 55 + slack
                and -6 - slack <= y2 - y1 <= 33 + slack
                and x1 - x <= 32 + slack
                and y1 - y <= 32 + slack
            ):
                complete = False
        if not visible:
            piles.append((y, x, "??", None))
        else:
            if overlapping:
                piles.append(
                    (y, x, "??", visible[0][2])
                    if visible[0][0] - x >= 22
                    else (y, x, visible[0][2], "??")
                )
            else:
                piles.append(
                    (y, x, visible[0][2], visible[1][2] if len(visible) == 2 else None)
                )
    return [
        [a, b] for _, _, a, b in sorted(piles, key=lambda p: (round(p[0] / 100), p[1]))
    ], complete and counted == len(marks)


def _recover_pair(frame, masks, white, board, piles):
    """Re-read one obscured corner without changing any other pile or role."""
    if (
        sum(c == "??" for pair in piles for c in pair) != 1
        or not any(a and b and "??" in (a, b) for a, b in piles)
        or any("?" in c for _, _, c in board)
    ):
        return None
    prior = None
    for margin in (12, 20):
        layers = _masks(frame[170:636], margin, margin, red_floor=165 - margin)
        if prior is None and all(
            np.array_equal(new, base[170:636]) for new, base in zip(layers, masks)
        ):
            return None
        marks = [(x, y + 170, c) for x, y, c in _scan(layers, 0, len(layers[0]), False)]
        if (
            len(marks) != len(board) + 1
            or any("?" in c for _, _, c in marks)
            or len({c for _, _, c in marks}) != len(marks)
            or any(
                not any(
                    c == d and abs(x - u) <= 3 and abs(y - v) <= 4 for u, v, d in marks
                )
                for x, y, c in board
            )
        ):
            return None
        groups, valid = _piles(white, marks)
        if (
            not valid
            or len(groups) != len(piles)
            or any(
                (a != "??" and a != b) or (a == "??" and b is None)
                for old, new in zip(piles, groups)
                for a, b in zip(old, new)
            )
        ):
            return None
        if prior is not None and any(
            c != d or abs(x - u) > 3 or abs(y - v) > 4
            for (x, y, c), (u, v, d) in zip(prior, marks)
        ):
            return None
        prior = marks
    return marks, groups, True


def _read_board(frame, masks, white, *, ink=None):
    """Retry unclear indices on this frame, keeping the original pile outlines."""
    board = _scan(masks, 170, 636, False, ink=ink)
    piles, complete = _piles(white, board)
    codes = [c for _, _, c in board]
    original = board, piles, complete
    if complete and len(set(codes)) == len(codes) and all("?" not in c for c in codes):
        return original
    if not piles:
        return original

    # Fine detail on the court cards can resemble another corner. A real pair
    # must still pass _piles on the unsmoothed white mask, even after filtering.
    candidate = None
    for sigma, margin in (
        (0.65, 0),
        (0.9, 0),
        (0.65, 5),
        (0.9, 5),
        (1.05, 5),
        (0.5, 0),
    ):
        region = cv.GaussianBlur(frame[170:636], (5, 5), sigma)
        layers = _masks(region, red_margin=margin)
        marks = [(x, y + 170, c) for x, y, c in _scan(layers, 0, len(region), False)]
        groups, valid = _piles(white, marks)
        identities = [c for _, _, c in marks]
        if (
            not valid
            or not marks
            or any("?" in c for c in identities)
            or len(identities) != len(set(identities))
        ):
            continue
        # A partial cover may now be actionable. A complete reread with a
        # different rank or ink colour must invalidate that fallback.
        if (
            complete
            and ink
            and any(
                c[0] != "?"
                and (x, y) in ink
                and not any(
                    abs(x - u) <= 3
                    and abs(y - v) <= 8
                    and d[0] == c[0]
                    and d[1] in ink[x, y]
                    for u, v, d in marks
                )
                for x, y, c in board
            )
        ):
            return board, piles, False
        if candidate is not None:
            prior, previous = candidate
            if (
                groups != previous
                or len(marks) != len(prior)
                or any(
                    c != d or abs(x - u) > 3 or abs(y - v) > 8
                    for (x, y, c), (u, v, d) in zip(prior, marks)
                )
            ):
                return original
            # Use the read that retained more of the top strokes. Preserve
            # all coordinates from one scan so a drag targets the same card.
            if sum(y for _, y, _ in prior) < sum(y for _, y, _ in marks):
                marks = prior
            break
        candidate = marks, groups
    else:
        # Try faint ink only after every normal retry has failed. Never
        # override even a single conflicting, complete interpretation.
        if not complete and candidate is None:
            pair = _recover_pair(frame, masks, white, board, piles)
            if pair:
                return pair
        return original

    # A missing top stroke can shorten the raw index by up to 8 rows.
    # Keep the horizontal limit tighter to distinguish overlapping corners.
    for x, y, c in board:
        if c[0] == "?":
            # A spurious marker inside a portrait may disappear. If the
            # corner is still there, its known suit must be preserved.
            if c[1] != "?" and any(
                abs(x - u) <= 3 and abs(y - v) <= 8 and c[1] != d[1]
                for u, v, d in marks
            ):
                return original
            continue
        if not any(
            abs(x - u) <= 3
            and -3 <= y - v <= 8
            and c[0] == d[0]
            and (
                c[1] == "?"
                or c == d
                or (codes.count(c) > 1 and {c[1], d[1]} in ({"C", "S"}, {"D", "H"}))
            )
            for u, v, d in marks
        ):
            return original
    return marks, groups, True


def _hand_covered(white, hand, footer):
    """Do the identified indices span the visible fan, including its left edge?"""
    if not hand:
        return False
    columns = np.flatnonzero(
        (white[footer - 150 : footer - 28] > 0).mean(axis=0) > 0.42
    )
    if len(columns) < 70:
        return False
    return hand[0][0] - columns[0] <= 47 and columns[-1] - hand[-1][0] <= 211


def _spacing_ok(hand):
    gaps = [b[0] - a[0] for a, b in pairwise(hand)]
    return not gaps or (
        min(gaps) > 35 and max(gaps) < 190 and max(gaps) <= min(gaps) * 1.48
    )


def _regular_centers(hand, widths):
    """Check a full fan by measured rank centres, not the uneven left edges."""
    if not 8 <= len(hand) <= 13 or not widths:
        return False
    if any("?" in c or (x, y, c) not in widths for x, y, c in hand):
        return False
    if len({c for _, _, c in hand}) != len(hand) or any(
        b[0] - a[0] < 26 for a, b in pairwise(hand)
    ):
        return False
    return _aligned_ranks([(x, y, widths[x, y, c]) for x, y, c in hand])


def _aligned_ranks(ranks, *, gap=None):
    # A missing outer card can still leave perfectly even internal gaps.
    # Require both ends of a full fan and a continuous arc of indices.
    centers = [x + w / 2 for x, y, w in ranks]
    if not (16 <= centers[0] <= 43 and 384 <= centers[-1] <= 418):
        return False
    step = (centers[-1] - centers[0]) / (len(ranks) - 1 + (gap is not None))
    if not 30 <= step <= 56:
        return False
    for i, (a, b) in enumerate(pairwise(ranks), 1):
        pitch = 2 if gap == i else 1
        if b[0] - a[0] < 24 or not -14 * pitch <= b[1] - a[1] <= 4:
            return False
        if abs(centers[i] - centers[i - 1] - pitch * step) > 7:
            return False
        index = i + (gap is not None and i >= gap)
        if abs(centers[i] - centers[0] - index * step) > 6:
            return False
    return True


def _interrupted_fan(slots):
    """One missing interior rank. Never estimate a touch point for the hole."""
    if not 7 <= len(slots) <= 12 or _spacing_ok(slots):
        return False
    gaps = [b[0] - a[0] for a, b in pairwise(slots)]
    if max(gaps) <= 56:
        return False
    return _aligned_ranks([p[:3] for p in slots], gap=gaps.index(max(gaps)) + 1)


def _rank_slots(layers):
    """Find a whole row of ranks even when their suit symbols touch."""
    slots = []
    for color, layer in enumerate(layers):
        labels, parts = _parts(layer)
        marks = sorted(
            (
                p
                for p in parts
                if 24 <= p[2] <= 90 and 64 <= p[4] <= 89 and 7 <= p[3] <= 46
            ),
            key=lambda p: p[1],
        )
        used = set()
        for part in marks:
            i, x, y, w, h, area = part
            if i in used:
                continue
            # Do not pair a narrow rank with the 1 of the following 10.
            for other in marks:
                # The next card may clip the outer stroke of the zero.
                # Allow a small ink deficit only beside a narrower 1.
                if (
                    w <= other[3]
                    and (
                        area < other[5]
                        or (area <= 1.10 * other[5] and w + 2 <= other[3])
                    )
                    and _ten_neighbour(labels, part, other, 2)
                ):
                    w = other[1] + other[3] - x
                    used.add(other[0])
                    break
            slots.append((x, y, w, h, color))
    return sorted(slots)


def _isolated_indices(layers, slots, scale, inset):
    # Separate adjoining suit symbols at the next card's left margin.
    # Only the recognition pass sees these tiles. Drags use original coordinates.
    tile = 78
    packed = np.zeros((2, 170, len(slots) * tile), np.uint8)
    for k, (x, y, w, h, color) in enumerate(slots):
        cx = x + w // 2
        left, right = cx - 31, cx + 31
        if k and slots[k - 1][4] == color:
            left = cx - inset
        if k + 1 < len(slots) and slots[k + 1][4] == color:
            nx, _, nw, _, _ = slots[k + 1]
            right = min(right, nx + nw // 2 - inset)
        left = max(0, left)
        column = k * tile + tile // 2 - cx
        packed[color, 6 : 6 + h, column + x : column + x + w] = layers[color][
            y : y + h, x : x + w
        ]
        packed[color, 6 + h : 66 + h, column + left : column + right] = layers[color][
            y + h : y + h + 60, left:right
        ]
    scaled = tuple(
        cv.resize(m, None, fx=scale, fy=scale, interpolation=cv.INTER_NEAREST)
        for m in packed
    )
    result = {}
    for x, y, c in _scan(scaled, 0, len(scaled[0]), True, isolated=True):
        k = int(x / scale) // tile
        if k >= len(slots) or k in result or abs(y / scale - 6) > 3:
            return {}
        if abs(x / scale - k * tile - (tile // 2 - slots[k][2] // 2)) > 3:
            return {}
        result[k] = c
    return result


def _separate_fan(masks, footer, hand, widths, *, defence=False):
    """Retry touching suits only when the rank row independently fits a full fan."""
    top = footer - 240
    layers = tuple(m[top:footer] for m in masks)
    slots = _rank_slots(layers)
    if not (
        (8 <= len(slots) <= 13 and _aligned_ranks([p[:3] for p in slots]))
        or (defence and _interrupted_fan(slots))
    ):
        return hand
    scans = [
        _isolated_indices(layers, slots, scale, inset)
        for scale, inset in ((0.90, 18), (0.95, 20), (0.92, 22))
    ]
    # One scale can keep both strokes of a compressed 10 while the others
    # yield only its suit. Require a second complete read and no conflicts.
    if min(p[3] for p in slots) >= 73 and any(
        sum(s.get(i, "?")[0] == "T" for s in scans) == 1 for i in range(len(slots))
    ):
        scans.append(_isolated_indices(layers, slots, 0.85, 20))
    found = []
    sizes = {}
    for i, (x, y, w, h, color) in enumerate(slots):
        votes = [s.get(i, "??") for s in scans]
        clear = [c for c in votes if "?" not in c]
        c = (
            clear[0]
            if len(clear) >= 2 and all(_compatible_card(v, clear[0]) for v in votes)
            else "??"
        )
        mark = (x, y + top, c)
        found.append(mark)
        sizes[mark] = w
    known = [c for _, _, c in found if c != "??"]
    if defence and len(known) != len(set(known)):
        # A clipped suit can look like its neighbour. Disqualify both
        # copies, keeping only unrelated independently verified corners.
        repeated = {c for c in known if known.count(c) > 1}
        found = [(x, y, "??" if c in repeated else c) for x, y, c in found]
        known = [c for c in known if c not in repeated]
        sizes = {mark: slot[2] for mark, slot in zip(found, slots)}
    if (
        len(known) < max(7, len(slots) - 5)
        or len(set(known)) != len(known)
        or len(known) <= sum("?" not in c for _, _, c in hand)
    ):
        return hand
    # The game groups the hand by suit in ascending order. A contradiction
    # vetoes this extra scan. Never use that ordering to invent a card.
    seen = set()
    for suit, group in groupby(known, key=lambda card: card[1]):
        ranks = [RANKS.index(c[0]) for c in group]
        if suit in seen or ranks != sorted(ranks):
            return hand
        seen.add(suit)
    # Neither a different rank nor a displaced label may overwrite earlier evidence.
    for x, y, c in hand:
        if not any(
            (
                abs(x - u) <= 4
                or (
                    c[0] == "?"
                    and d[0] == "T"
                    and 0.13 * slots[i][3] <= x - u <= 0.36 * slots[i][3]
                )
            )
            and abs(y - v) <= 5
            and (
                _compatible_card(c, d)
                or (
                    d == "??"
                    and c not in known
                    and all(
                        a == "?" or b == "?" or a == b
                        for s in scans
                        for a, b in zip(s.get(i, "??"), c)
                    )
                )
            )
            for i, (u, v, d) in enumerate(found)
        ):
            return hand
    widths.clear()
    widths.update(sizes)
    return found


def _ten_spacing(hand, *, retry=False):
    """Check a dense fan using rank centres. Keep the original drag coordinates."""
    if len(hand) < 10 or any("?" in c for _, _, c in hand):
        return False
    # _scan returns left edges. In the 486px frame the two-digit 10 starts
    # about 8px earlier, making the preceding gap short and the next long.
    if not any(
        card[0] == "T" and x - hand[i - 1][0] <= 35 and hand[i + 1][0] - x >= 44
        for i, (x, _, card) in enumerate(hand[1:-1], 1)
    ):
        return False
    if any(b[0] - a[0] < 32 or abs(b[1] - a[1]) > 14 for a, b in pairwise(hand)):
        return False
    centers = [x + (8 if card[0] == "T" else 0) for x, _, card in hand]
    gaps = [b - a for a, b in pairwise(centers)]
    if min(gaps) < 36 or max(gaps) > 52:
        return False
    if max(gaps) <= min(gaps) * 1.30:
        return True
    # One shifted corner shortens one gap and lengthens the next. On the
    # two retry scans only, also check every rank against the full fan.
    step = (centers[-1] - centers[0]) / (len(centers) - 1)
    return (
        retry
        and max(gaps) <= 48
        and all(abs(x - (centers[0] + i * step)) <= 5 for i, x in enumerate(centers))
    )


def _wide_pair(white, hand, footer):
    """Two remaining cards can be spread apart. Require both separate faces."""
    if len(hand) != 2 or not 190 <= hand[1][0] - hand[0][0] <= 222:
        return False
    # Only use the upper parts, where the tilted cards are still separated.
    top = footer - 222
    _, parts = _parts(white[top : footer - 60])
    faces = sorted((x, y, w, h) for _, x, y, w, h, n in parts if n >= 3700)
    if len(faces) != 2 or abs(faces[0][1] - faces[1][1]) > 25:
        return False
    for (cx, cy, _), (x, y, w, h) in zip(hand, faces):
        if not (
            155 <= w <= 215
            and h >= 90
            and 4 <= cx - x <= 43
            and 3 <= cy - top - y <= 48
        ):
            return False
    return len(_visible_sources(white, hand, footer, include_gaps=True)) == 2


def _compact_fan(hand):
    """A regular large fan can be tighter than a normal six-card fan."""
    if len(hand) < 10:
        return False
    gaps = [b[0] - a[0] for a, b in pairwise(hand)]
    return 32 <= min(gaps) <= 35 and max(gaps) <= min(gaps) * 1.35


def _visible_sources(white, hand, footer, *, include_gaps=False, separated=False):
    """Keep only readable corners with room to start a drag on this card."""
    sources = []
    for i, (x, y, card) in enumerate(hand):
        if (
            (not include_gaps and "?" in card)
            or x + 28 > white.shape[1]
            or y + 100 >= footer
        ):
            continue
        # A doubled OCR mark or an overlapping neighbour invalidates only
        # the affected corners. A missed card elsewhere is immaterial.
        gap = 26 if separated else 32
        if (i and x - hand[i - 1][0] < gap) or (
            i + 1 < len(hand) and hand[i + 1][0] - x < gap
        ):
            continue
        strip = white[y : y + 100, x : x + 28]
        if cv.countNonZero(strip) >= strip.size * 0.42:
            sources.append(card)
    return sources


def _rescan_fan(layers, top):
    sizes = {}
    found = _read_hand(layers, 240, widths=sizes)
    scan = [(x, y + top, c) for x, y, c in found]
    widths = {p: sizes[q] for p, q in zip(scan, found) if q in sizes}
    return scan, widths


def _reread_large_hand(frame, hand, footer, *, widths=None):
    """Resolve compressed indices only on agreement of two full, aligned scans."""
    if len(hand) < 8 or not any("?" in c for _, _, c in hand):
        return hand
    # A missing 10 can itself be the reason the raw gaps look uneven.
    # Reject overlaps and jumps here, check the exact spacing after decoding.
    if any(
        not 26 <= b[0] - a[0] <= 90 or abs(a[1] - b[1]) > 14 for a, b in pairwise(hand)
    ):
        return hand
    top = footer - 240
    prior = None
    for margin in (5, 11):
        layers = _masks(frame[top:footer], red_margin=margin, black_margin=margin)
        scan, sizes = _rescan_fan(layers, top)
        if len(scan) != len(hand) or not (
            _spacing_ok(scan)
            or _compact_fan(scan)
            or _ten_spacing(scan)
            or _regular_centers(scan, sizes)
        ):
            return hand
        if len({c for _, _, c in scan}) != len(scan):
            return hand
        for (x, y, c), (u, v, d) in zip(hand, scan):
            if (
                "?" in d
                or abs(x - u) > 3
                or abs(y - v) > 4
                or any(a != "?" and a != b for a, b in zip(c, d))
            ):
                return hand
        if prior is not None and any(
            c != d or abs(x - u) > 3 or abs(y - v) > 4
            for (x, y, c), (u, v, d) in zip(prior, scan)
        ):
            return hand
        prior = scan
    if widths is not None:
        widths.clear()
        widths.update(sizes)
    return prior


def _recover_gap(frame, hand, footer, *, widths=None):
    """A missing middle index leaves an oversized gap in the fan."""
    if (
        len(hand) < 3
        or _spacing_ok(hand)
        or _compact_fan(hand)
        or _regular_centers(hand, widths)
    ):
        return hand
    top = footer - 240
    first = None
    for margin in (7, 12):
        layers = _masks(frame[top:footer], red_margin=4, black_margin=margin)
        found, sizes = _rescan_fan(layers, top)
        if (
            len(found) != len(hand) + 1
            or not (
                _spacing_ok(found)
                or _compact_fan(found)
                or _regular_centers(found, sizes)
            )
            or any("?" in c for _, _, c in found)
        ):
            return hand
        if first is not None and any(
            c != d or abs(x - u) > 3 or abs(y - v) > 3
            for (x, y, c), (u, v, d) in zip(first, found)
        ):
            return hand
        first = found
    if all(
        any(c == d and abs(x - u) <= 3 and abs(y - v) <= 3 for u, v, d in found)
        for x, y, c in hand
    ):
        if widths is not None:
            widths.clear()
            widths.update(sizes)
        return found
    return hand


def _footer(frame):
    # The recording can include Android's navigation strip. Find the very
    # bottom of the money bar above it, without relative full-screen offsets.
    hh = frame.shape[0]
    if (frame[-1].max(axis=1) < 50).mean() > 0.85:
        light_rows = (frame[-110:].min(axis=2) > 170).mean(axis=1)
        edge = np.flatnonzero(light_rows > 0.8)
        if len(edge):
            navigation = len(light_rows) - 1 - int(edge[-1])
            if 25 <= navigation <= 90:
                hh -= navigation
    light = frame[hh - 130 : hh].min(axis=2)
    rows = (light > 235).mean(axis=1)
    bars = np.where(rows < 0.81)[0]
    if len(bars) == 0:
        return None
    bottom = hh - 130 + int(bars[-1]) + 1
    return bottom - 100


def _throw_target(frame, sx, sy):
    """Find clear felt away from the deck, the hand and occupied piles."""
    for y in (432, 531, 342):
        for x in (243, 363, 135):
            area = frame[y - 36 : y + 36, x - 34 : x + 34]
            b, g, r = cv.split(area)
            if (cv.subtract(cv.max(b, g), r) > 42).mean() > 0.96:
                return [round(x * sx), round(y * sy)]
    return None


def _suspect_cover(hand, piles, trump):
    """One impossible cover may have a misread suit. Keep the rank and ink only."""
    wrong = [i for i, (a, b) in enumerate(piles) if b and not beats(b, a, trump)]
    if len(wrong) != 1:
        return None
    index = wrong[0]
    attack, card = piles[index]
    colors = "CS" if card[1] in "CS" else "DH"
    partial = [list(pair) for pair in piles]
    partial[index] = [attack, card[0] + "?"]
    allowed = cover_suits(hand, partial, trump, colors)
    if len(allowed) != 1:
        return None
    return partial, allowed, card


def _covered_indices(white, board, piles, trump):
    """Keep overlap evidence for history, never expose an invisible target."""
    if (
        not 2 <= len(piles) <= 6
        or not any("??" in pair for pair in piles)
        or not any(b is None for _, b in piles)
        or any("?" in c for _, _, c in board)
        or any(a == "??" and not b for a, b in piles)
        or any(b and "??" not in (a, b) and not beats(b, a, trump) for a, b in piles)
    ):
        return False
    checked, valid = _piles(white, board, allow_overlap=True)
    faces = [c for pair in piles for c in pair if c and c != "??"]
    return (
        valid and checked == piles and sorted(faces) == sorted(c for _, _, c in board)
    )


def _separate_defence(white, board, piles, cards, trump):
    """Only direct drags onto isolated singles beside one ambiguous outline."""
    if (
        trump not in tuple(SUITS)
        or not 2 <= len(piles) <= 6
        or sum(b == "??" for _, b in piles) != 1
        or not any(b is None for _, b in piles)
    ):
        return False
    faces = [c for pair in piles for c in pair if c and c != "??"]
    if (
        any("?" in c for c in faces)
        or any("?" in a for a, _ in piles)
        or len(set(cards + faces)) != len(cards) + len(faces)
        or sorted(faces) != sorted(c for _, _, c in board)
        or any(b and b != "??" and not beats(b, a, trump) for a, b in piles)
    ):
        return False
    # Check every outline again. Only the single broad shape can fail the
    # single-card test. Missing contours, merged piles and extra marks block.
    checked, valid = _piles(white, board, allow_overlap=True)
    return valid and checked == piles


def _duplicate_defence(white, board, piles, trump):
    """Locate a lone exposed card also misread under an impossible cover."""
    singles = [a for a, b in piles if b is None]
    invalid = [i for i, (a, b) in enumerate(piles) if b and not beats(b, a, trump)]
    if len(singles) != 1 or len(invalid) != 1 or piles[invalid[0]][0] != singles[0]:
        return None
    # Card codes cannot key a coordinate map here. Reuse the physical
    # contours with unique mark indices, including when pile order changes.
    indexed, valid = _piles(white, [(x, y, i) for i, (x, y, _) in enumerate(board)])
    if not valid or len(indexed) != len(piles):
        return None
    idx = next(i for i, (_, b) in enumerate(piles) if b is None)
    mark, other = indexed[idx]
    if other is not None or board[mark][2] != singles[0]:
        return None
    return invalid[0], board[mark]


def _recheck_done(white, board, piles, cards, trump):
    """Revalidate every physical pair before removing one stray unreadable mark."""
    if not 3 <= len(piles) <= 6 or not all(b for _, b in piles):
        return None
    labels = [*cards, *(c for pair in piles for c in pair)]
    if (
        any("?" in c for c in labels)
        or len(set(labels)) != len(labels)
        or any(not beats(b, a, trump) for a, b in piles)
        or visible_moves(cards, piles, trump, "done")
    ):
        return None
    marks = [m for m in board if m[2] != "??"]
    if len(marks) != 2 * len(piles) or len(board) - len(marks) > 1:
        return None
    # Never discard a possible card on a white face or a legible extra index.
    for x, y, c in board:
        if c == "??":
            # Test the stroke itself. A neighbouring face may start only
            # a few pixels away when three pairs share one row.
            patch = white[y : y + 60, x - 4 : x + 5]
            if patch.size != 540 or cv.countNonZero(patch) > patch.size * 0.3:
                return None
    boxes = []
    paired, valid = _piles(white, marks, trace=boxes, recheck_pairs=True)
    for x, y, c in board:
        if c == "??" and any(
            l <= x < l + w and t <= y < t + h
            for l, t, w, h in (box["rect"] for box in boxes)
        ):
            return None
    if valid and paired == piles:
        return marks
    return None


def _obscured_pair(white, board, piles, hand, trump):
    """Keep evidence only when one unreadable interior mark hid a legal cover."""
    marks = [m for m in board if m[2] != "??"]
    if len(marks) != len(board) - 1 or len(marks) != 2 * len(piles):
        return None
    outlines = []
    checked, valid = _piles(white, marks, trace=outlines)
    if (
        not valid
        or len(checked) != len(piles)
        or any(not b or not beats(b, a, trump) for a, b in checked)
        or visible_moves(hand, checked, trump, "done")
    ):
        return None
    changed = [i for i, (old, new) in enumerate(zip(piles, checked)) if old != new]
    if len(changed) != 1:
        return None
    i = changed[0]
    attack, cover = checked[i]
    if piles[i] != [attack, None]:
        return None
    x, y, _ = next(m for m in board if m[2] == "??")
    for box in outlines:
        left, top, width, height = box["rect"]
        if not (left <= x < left + width and top <= y < top + height):
            continue
        corners = box["marks"]
        # A third corner along the top edge may be a real card.
        if (
            [m[2] for m in corners] == [attack, cover]
            and x > corners[1][0]
            and y >= max(m[1] for m in corners) + 12
        ):
            return {"piles": checked, "pair": (attack, cover)}
    return None


def _extra_index(hand):
    """A low mark inside the fan, off the line joining two actual corners."""
    for i, (x, y, code) in enumerate(hand[1:-1], 1):
        if code != "??":
            continue
        left, top, _ = hand[i - 1]
        right, bottom, _ = hand[i + 1]
        if (
            left < x < right
            and y >= max(top, bottom) + 10
            and abs(top - bottom) <= 24
            and _spacing_ok(hand[:i] + hand[i + 1 :])
        ):
            return True
    return False


def _pass_candidate(hand, board, piles, board_ok, spaced):
    """Keep only two narrow ambiguities for verification against a sent drag."""
    if not 1 <= len(piles) <= 6 or any("?" in c for _, _, c in board):
        return False
    missing = [c for _, _, c in hand if "?" in c]
    if missing == ["??"] and board_ok:
        # A portrait may contribute an extra false index inside the fan.
        visible = [p for p in hand if p[2] != "??"]
        return hand[0][2] != "??" and hand[-1][2] != "??" and _spacing_ok(visible)
    # A single broad outline can look like an overlap. All previous pairs
    # must be accounted for. The missing corner has no actual OCR mark.
    return (
        not missing
        and spaced
        and not board_ok
        and len(board) == 2 * len(piles) - 1
        and sum(b == "??" for _, b in piles) == 1
        and {c for _, _, c in board} == {c for pair in piles for c in pair if c != "??"}
    )


def _compatible_card(raw, read):
    if raw is None or read is None:
        return raw is read
    return all(a == "?" or a == b for a, b in zip(raw, read))


def _duplicate_read(raw, read, expected, attacks):
    """Resolve one impossible repetition, retaining the independently known copy."""
    hand = raw["hand"]
    if (
        raw.get("issue") != "duplicate"
        or hand != read["hand"]
        or not expected
        or set(hand) != set(expected)
        or len(hand) != len(set(hand))
    ):
        return False
    changes = [
        (i, j, a, b)
        for i, (before, after) in enumerate(zip(raw["piles"], read["piles"]))
        for j, (a, b) in enumerate(zip(before, after))
        if a != b
    ]
    if len(changes) != 1:
        return False
    i, j, seen, fixed = changes[0]
    cards = [*hand, *(c for pair in raw["piles"] for c in pair if c)]
    if (
        not seen
        or not fixed
        or cards.count(seen) != 2
        or fixed in cards
        or len(cards) != len(set(cards)) + 1
        or any("?" in c for c in cards)
        or not (
            seen[1] == fixed[1]
            or (seen[0] == fixed[0] and {seen[1], fixed[1]} in ({"C", "S"}, {"D", "H"}))
        )
    ):
        return False
    target, cover = raw["piles"][i]
    if j == 0:
        # A newly added, uncovered attack cannot also be in our verified hand.
        return raw["action"] == "take" and cover is None and seen in hand
    return (
        raw["action"] in ("done", "pass")
        and target == seen
        and target in attacks
        and attacks[target] in (None, fixed)
        and beats(fixed, target, read["trump"])
    )


def _attack_suit_read(raw, read, expected, attacks):
    """Only one illegal pair may change, and only its attack's same-colour suit."""
    hand, piles, trump = raw["hand"], read["piles"], raw["trump"]
    geometry = raw["attack_check"]
    if (
        raw.get("issue") != "board"
        or raw["action"] not in ("done", "pass")
        or not isinstance(raw.get("stock_empty"), bool)
        or trump not in tuple(SUITS)
        or hand != read["hand"]
        or (expected and set(hand) != set(expected))
        or set(geometry.get("centers", {})) != set(hand)
        or set(read.get("centers", {})) != set(hand)
        or not geometry.get("button")
        or read.get("button") != geometry["button"]
        or not 1 <= len(piles) <= 6
    ):
        return False
    changed = [(old, new) for old, new in zip(raw["piles"], piles) if old != new]
    if len(changed) != 1:
        return False
    (seen, cover), (fixed, other) = changed[0]
    if (
        not seen
        or not fixed
        or not cover
        or cover != other
        or seen[0] != fixed[0]
        or {seen[1], fixed[1]} not in ({"S", "C"}, {"H", "D"})
        or beats(cover, seen, trump)
        or any(b and not beats(b, a, trump) for a, b in piles)
    ):
        return False
    cards = [*hand, *(c for pair in piles for c in pair if c)]
    current = dict(piles)
    return len(cards) == len(set(cards)) and all(
        a in current and (b is None or current[a] == b) for a, b in attacks.items()
    )


def _compatible_read(raw, read, trump, expected, attacks):
    """Fill gaps or repair a provably impossible position."""
    if (
        not read
        or read.get("uncertain", True)
        or read.get("action") not in ("lead", "take", "done", "pass")
        or raw["action"] not in ("unknown", read["action"])
        or raw["trump"] not in ("?", read["trump"])
        or trump not in (None, "?", read["trump"])
        or raw.get("stock_empty") not in (None, read["stock_empty"])
        or len(raw["piles"]) != len(read["piles"])
    ):
        return False
    if raw.get("issue") == "duplicate":
        return _duplicate_read(raw, read, expected, attacks)
    geometry = raw.get("attack_check")
    if geometry and not geometry.get("ink"):
        return _attack_suit_read(raw, read, expected, attacks)
    for pair, other in zip(raw["piles"], read["piles"]):
        if not all(_compatible_card(a, b) for a, b in zip(pair, other)):
            return False
        if geometry and "?" in pair[0] and other[0][1] not in geometry["ink"]:
            return False
    hand, complete = raw["hand"], read["hand"]
    # If every readable corner still fits the last confirmed hand, a retry
    # cannot silently replace a remembered card with a different one.
    if (
        expected
        and len(expected) == len(complete)
        and set(complete) != set(expected)
        and all(c in expected for c in hand if "?" not in c)
    ):
        return False
    if len(hand) != len(complete):
        # A dropped or extra corner must agree with the previously known hand.
        if not expected or set(complete) != set(expected):
            return False
        if len(hand) == len(complete) + 1 and hand.count("??") == 1:
            return [c for c in hand if c != "??"] == complete
        if len(hand) + 1 == len(complete):
            return any(
                hand == complete[:i] + complete[i + 1 :] for i in range(len(complete))
            )
        return False
    return all(_compatible_card(a, b) for a, b in zip(hand, complete))


def _same_read(first, second):
    if any(
        first.get(k) != second.get(k)
        for k in ("action", "hand", "piles", "trump", "stock_empty", "moves")
    ):
        return False
    # Both scans refer to the same image. Allow a small glyph-edge shift only.
    for key in ("centers", "targets"):
        a, b = first.get(key, {}), second.get(key, {})
        if a.keys() != b.keys() or any(
            abs(x - y) > 16 for c in a for x, y in zip(a[c], b[c])
        ):
            return False
    return all(first.get(key) == second.get(key) for key in ("button", "throw_target"))


def _visible_lead(raw, first, second, trump, discarded):
    """Keep the fan uncertain. Only a clear, isolated corner can start a trick."""
    if trump not in (None, "?", raw["trump"]):
        return raw
    candidates = dict(raw["lead_check"])
    for read in (first, second):
        if (
            not read
            or not read.get("lead_check")
            or read.get("piles") != []
            or any(read.get(k) != raw[k] for k in ("action", "trump", "stock_empty"))
        ):
            return raw
        corners = read["lead_check"]
        candidates = {
            c: xy
            for c, xy in candidates.items()
            if c in corners
            and c not in discarded
            and all(abs(a - b) <= 16 for a, b in zip(xy, corners[c]))
        }
    if not candidates:
        return raw
    result = dict(
        raw,
        lead_cards=list(candidates),
        centers={**raw.get("centers", {}), **candidates},
    )
    result["report"] = report(result)
    return result


def _covered_done(raw, first, second, trump, expected, discarded):
    """Release only Done when the board is clear but the fan is cropped."""
    if trump not in (None, "?", raw["trump"]):
        return raw
    table = {c for pair in raw["piles"] for c in pair}
    if not table.union(raw["hand"]).isdisjoint(discarded):
        return raw
    # A missing corner may still offer a known throw. Let a better read
    # resolve that case rather than ending the attack prematurely.
    ranks = {c[0] for c in table}
    if expected and (
        not set(raw["hand"]).issubset(expected)
        or any(c[0] in ranks for c in expected if c not in table)
    ):
        return raw
    for read in (first, second):
        if (
            not read
            or read.get("done_check") != raw["done_check"]
            or not _same_read(raw, read)
        ):
            return raw
    result = dict(raw, done_only=raw["done_check"])
    result["report"] = report(result)
    return result


def _shared_cover(raw, partial, full, trump, expected, discarded):
    """Two reads agree on a cover, but one lost a different hand corner."""
    if (
        raw.get("action") != "take"
        or raw.get("issue") != "hand"
        or partial.get("issue") != "spacing"
        or not partial.get("cover_only")
        or not _compatible_read(raw, full, trump, expected, {})
        or any(
            raw.get(k) != read.get(k)
            for read in (partial, full)
            for k in ("action", "piles", "trump", "stock_empty")
        )
    ):
        return raw
    hand = full["hand"]
    visible = set(hand) | {c for pair in full["piles"] for c in pair if c}
    if (
        len(raw["hand"]) != len(hand)
        or len(partial["hand"]) + 1 != len(hand)
        or not visible.isdisjoint(discarded)
        or not any(
            "?" in c and hand[:i] + hand[i + 1 :] == partial["hand"]
            for i, c in enumerate(raw["hand"])
        )
    ):
        return raw
    for key in ("centers", "targets"):
        for card, xy in partial[key].items():
            other = full[key].get(card)
            if not other or any(abs(x - y) > 16 for x, y in zip(xy, other)):
                return raw
    # Keep only verified same-suit drags. Never infer Take or learn the
    # unconfirmed card from the single scan that could read it.
    sources = [
        c
        for c in partial["cover_cards"]
        if any(
            not b and a[1] == c[1] and beats(c, a, full["trump"])
            for a, b in full["piles"]
        )
    ]
    if not sources:
        return raw
    result = dict(
        partial,
        cover_cards=sources,
        rescanned=True,
        moves=visible_moves(sources, full["piles"], full["trump"], "take"),
    )
    result["report"] = report(result)
    return result


def _trump_only(state):
    """Recheck a crowded fan only if the visible defence would spend a trump."""
    if (
        state.get("action") != "take"
        or state.get("issue") not in ("hand", "spacing")
        or not state.get("cover_only")
        or len(state["hand"]) < 8
    ):
        return False
    covers = [
        (c, m["target"])
        for m in state["moves"]
        if m["kind"] == "cover"
        for c in m["cards"]
    ]
    return bool(covers) and all(
        c[1] == state["trump"] and c[1] != a[1] for c, a in covers
    )


def _before_trump(raw, first, second, trump, expected, discarded):
    """Verify a cheaper drag without interpreting the rest of the fan as complete."""
    if trump not in (None, "?", raw["trump"]) or not raw.get("cover_slots"):
        return raw
    attacks = [a for a, b in raw["piles"] if not b]
    board = {c for pair in raw["piles"] for c in pair if c}
    if not board.isdisjoint(discarded):
        return raw

    def near(p, q):
        return (
            p
            and q
            and len(p) == len(q) == 2
            and all(abs(x - y) <= 16 for x, y in zip(p, q))
        )

    for read in (first, second):
        if (
            not read
            or any(
                read.get(k) != raw[k]
                for k in ("action", "piles", "trump", "stock_empty")
            )
            or read.get("uncertain", True)
            and (
                not read.get("cover_only")
                or read.get("issue") not in ("hand", "spacing")
            )
            or any(
                not near(raw["targets"].get(a), read.get("targets", {}).get(a))
                for a in attacks
            )
        ):
            return raw
    # A completely missed slot can only be inserted using independent hand
    # memory and two full reads that agree on all positions.
    if len(first["hand"]) != len(raw["hand"]) or len(second["hand"]) != len(
        raw["hand"]
    ):
        if (
            not expected
            or not _same_read(first, second)
            or not all(
                _compatible_read(raw, read, trump, expected, {})
                for read in (first, second)
            )
        ):
            return raw
        hand = list(first["hand"])
        centers = dict(first["centers"])
        slots = [centers[c] for c in hand]
    else:
        hand = list(raw["hand"])
        centers = dict(raw["centers"])
        slots = raw["cover_slots"]
    sources = []
    for i, old in enumerate(hand):
        card = first["hand"][i]
        if (
            "?" in card
            or card != second["hand"][i]
            or not _compatible_card(old, card)
            or card in discarded
            or card in board
            or card in hand[:i] + hand[i + 1 :]
            or (expected and len(expected) == len(hand) and card not in expected)
            or not any(
                a[1] == card[1] and beats(card, a, raw["trump"]) for a in attacks
            )
            or not all(
                card in read.get("cover_cards", read["hand"])
                and near(slots[i], read["centers"].get(card))
                for read in (first, second)
            )
        ):
            continue
        hand[i] = card
        centers[card] = first["centers"][card]
        sources.append(card)
    if not sources:
        return raw
    result = dict(
        raw,
        hand=hand,
        centers=centers,
        cover_cards=sources,
        rescanned=True,
        moves=visible_moves(sources, raw["piles"], raw["trump"], "take"),
    )
    for key in ("hand_gap", "defence_gaps", "button"):
        result.pop(key, None)
    result["report"] = report(result)
    return result


def _rim_defence(raw, first, second, discarded):
    """Only permit a matching-suit drag on the sole unresolved attack."""
    for read in (first, second):
        if (
            not read
            or not read.get("rim_check")
            or not _same_read(raw, read)
            or not _same_read(raw["rim_check"], read["rim_check"])
        ):
            return raw
    check = raw["rim_check"]
    piles = check["piles"]
    (target,) = check["targets"]
    old = {c for pair in piles if pair[1] for c in pair}
    if (
        target[0] not in {c[0] for c in old}
        or not old.union(raw["hand"], [target]).isdisjoint(discarded)
        or any(b and not beats(b, a, raw["trump"]) for a, b in piles)
    ):
        return raw
    cards = [
        c for c in raw["hand"] if c[1] == target[1] and beats(c, target, raw["trump"])
    ]
    if not cards:
        return raw
    result = dict(
        raw,
        **check,
        cover_only=True,
        cover_cards=cards,
        moves=visible_moves(cards, piles, raw["trump"], "take"),
        edge_defence=True,
        rescanned=True,
    )
    result.pop("rim_check")
    result["report"] = report(result)
    return result


def _follow_defence(image, raw, last, trump, expected, discarded):
    """Verify one new rightmost attack after our last visible cover."""
    hand = raw["hand"]
    pairs = last["pairs"]
    check = raw["follow_check"]
    target = check["target"]
    seen = [c for pair in pairs for c in pair]
    cards = [*hand, *seen, target]
    if (
        raw.get("issue") != "transition"
        or raw["action"] != "take"
        or raw["trump"] != trump
        or raw["stock_empty"] != last["stock_empty"]
        or hand != last["hand"]
        or (expected and set(hand) != set(expected))
        or len(pairs) != len(raw["piles"]) - 1
        or len(cards) != len(set(cards))
        or not set(cards).isdisjoint(discarded)
        or any(not c or "?" in c for c in cards)
        or any(not beats(b, a, trump) for a, b in pairs)
        or target[0] not in {c[0] for c in seen}
    ):
        return raw
    # Only repair a physically impossible duplicate in a previously
    # confirmed pair. The new scan must read the original pair directly.
    differences = [(a, b) for a, b in zip(raw["piles"][:-1], pairs) if a != b]
    if differences:
        wrong, previous = differences[0]
        if (
            len(differences) != 1
            or previous not in last["proven"]
            or wrong[1] != previous[1]
            or wrong[0] not in hand
            or wrong[0][0] != previous[0][0]
            or {wrong[0][1], previous[0][1]} not in ({"S", "C"}, {"H", "D"})
            or beats(wrong[1], wrong[0], trump)
        ):
            return raw
    legal = [c for c in hand if beats(c, target, trump)]
    sources = [c for c in legal if c[1] == target[1]]
    if not sources and (len(legal) != 1 or differences):
        return raw
    strict = check["both"]
    for mode, margin in ((cv.INTER_LINEAR, 8), (cv.INTER_LANCZOS4, 12)):
        other = read_table(image, interpolation=mode, ink_margin=margin)
        if not other or not other.get("follow_check"):
            return raw
        fresh = other["follow_check"]
        if (
            any(raw[k] != other[k] for k in ("hand", "action", "trump", "stock_empty"))
            or other["piles"] != [*pairs, [target, "??"]]
            or not _same_read(check, fresh)
        ):
            return raw
        strict |= fresh["both"]
        if sources and strict:
            break
    if not strict:
        return raw
    piles = [*pairs, [target, None]]
    result = dict(
        raw,
        piles=piles,
        centers=check["centers"],
        targets=check["targets"],
        cover_only=True,
        cover_cards=sources or legal,
        edge_defence=True,
        following_cover=True,
        rescanned=True,
        moves=visible_moves(sources or legal, piles, trump, "take"),
    )
    for key in ("follow_check", "edge_check", "rim_check", "button"):
        result.pop(key, None)
    result["report"] = report(result)
    return result


def _faint_hand(image, raw, first, expected, trump, discarded):
    """Recheck a single lost corner. Memory constrains, never supplies, the read."""
    if (
        raw.get("issue") not in ("spacing", "hand")
        or raw["action"] != "take"
        or not first
        or not first.get("uncertain")
        or first.get("issue") not in ("spacing", "hand")
        or not expected
        or trump not in ("S", "H", "D", "C")
        or raw["trump"] != trump
        or not raw.get("piles")
        or not any(b is None for a, b in raw["piles"])
        or raw.get("attack_check")
        or raw.get("cover_only")
        or sum("?" not in c for c in raw["hand"]) != len(expected) - 1
        or not {c for c in raw["hand"] if "?" not in c}.issubset(expected)
        or not set(expected).union(*raw["piles"]).isdisjoint(discarded)
    ):
        return raw
    reads = []
    for mode, margin in ((cv.INTER_CUBIC, 16), (cv.INTER_AREA, 20)):
        read = read_table(image, interpolation=mode, ink_margin=margin)
        if (
            not _compatible_read(raw, read, trump, expected, {})
            or not _compatible_read(first, read, trump, expected, {})
            or read["piles"] != raw["piles"]
            or set(read["hand"]) != set(expected)
            or not read.get("moves")
        ):
            return raw
        reads.append(read)
    if not _same_read(*reads):
        return raw
    return dict(reads[0], rescanned=True, faint_recheck=True)


def _rank_pass(raw, first, second, trump, expected, discarded):
    """Only Pass is independent of the hidden trump when no ranks match."""
    hand = raw["hand"]
    piles = raw["piles"]
    visible = [c for pair in piles for c in pair if c]
    if (
        raw.get("issue") != "trump"
        or raw["action"] != "pass"
        or trump not in tuple(SUITS)
        or not expected
        or set(hand) != set(expected)
        or len(set(hand + visible)) != len(hand) + len(visible)
        or not set(hand + visible).isdisjoint(discarded)
        or any(b and not beats(b, a, trump) for a, b in piles)
        or {c[0] for c in hand}.intersection(c[0] for c in visible)
        or any(
            not read
            or read.get("rank_pass_check") != raw["rank_pass_check"]
            or not _same_read(raw, read)
            for read in (first, second)
        )
    ):
        return raw
    result = dict(raw, trump=trump, pass_only=raw["rank_pass_check"], rescanned=True)
    result["report"] = report(result)
    return result


def _checked_take(raw, first, second, trump, expected, discarded):
    """Keep only a confirmed button for a stalled, otherwise unreadable fan."""
    seen = {c for c in raw["hand"] if "?" not in c}
    # One faint corner is still eligible for precise recovery. Do not
    # concede a known playable card because its contrast dropped briefly.
    if (
        expected
        and seen < set(expected)
        and len(expected) - len(seen) == 1
        and visible_moves(sorted(expected), raw["piles"], trump, "take")
    ):
        return raw
    if (
        not raw.get("take_check")
        or raw["trump"] != trump
        or not {c for pair in raw["piles"] for c in pair if c}.isdisjoint(discarded)
        or any(
            not read
            or read.get("take_check") != raw["take_check"]
            or not _same_read(raw, read)
            for read in (first, second)
        )
    ):
        return raw
    # This point is not actionable. The phone must still wait for a stable
    # attack, try memory and new reads, then confirm on a separate capture.
    return dict(raw, fallback_take=raw["take_check"])


def recover_frame(
    image,
    raw,
    *,
    trump=None,
    expected=None,
    discarded=(),
    attacks=None,
    confirmed_pairs=(),
    stalled=False,
    last_cover=None,
):
    """Retry a blocked turn locally. These reads still count as ONE frame."""
    geometry = raw.get("attack_check")
    # A partial corner still prefers own-play history. An impossible pair
    # with fully read indices needs two independent filters even after a drop.
    if geometry and not isinstance(geometry, dict):
        return raw
    suit_check = bool(geometry and not geometry.get("ink"))
    if suit_check and (raw.get("issue") != "board" or not geometry.get("centers")):
        return raw
    if geometry and not suit_check and attacks:
        return raw
    if last_cover and raw.get("follow_check") and image is not None and cv is not None:
        return _follow_defence(image, raw, last_cover, trump, expected, discarded)
    rim = raw.get("rim_check")
    if rim and (
        raw.get("action") != "take"
        or raw.get("issue") != "transition"
        or raw.get("trump") != trump
        or not expected
        or set(raw["hand"]) != set(expected)
    ):
        return raw
    if (
        cv is None
        or image is None
        or raw.get("phase") != "table"
        or not raw.get("uncertain")
        or raw.get("action") not in ("lead", "done", "take", "pass", "unknown")
        or not raw.get("hand")
        or (raw.get("issue") == "transition" and not (raw.get("pair_check") or rim))
        or (raw.get("cover_only") and not raw.get("cover_slots"))
        or raw.get("throw_suits")
    ):
        return raw
    pair_check = raw.get("pair_check")
    if pair_check:
        pairs = pair_check["piles"]
        if (
            raw["action"] != "done"
            or trump != raw["trump"]
            or pair_check["pair"] not in confirmed_pairs
            or not set(confirmed_pairs).issubset(map(tuple, pairs))
            or not expected
            or set(raw["hand"]) != set(expected)
            or not set(raw["hand"]).union(*pairs).isdisjoint(discarded)
        ):
            return raw
    # Area averaging can erase a narrow stroke. Read again from the original
    # RGB pixels with two different filters, without another VSPhone request.
    first = read_table(image, interpolation=cv.INTER_LINEAR, ink_margin=8)
    if raw.get("rank_pass_check") and first and first.get("rank_pass_check"):
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _rank_pass(raw, first, second, trump, expected, discarded)
    if rim:
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _rim_defence(raw, first, second, discarded)
    if pair_check:
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        for read in (first, second):
            if (
                not read
                or read.get("uncertain", True)
                or read.get("action") != "done"
                or read.get("hand") != raw["hand"]
                or read.get("piles") != pairs
                or read.get("trump") != trump
                or read.get("stock_empty") != raw["stock_empty"]
                or read.get("moves")
                or not read.get("button")
            ):
                return raw
        if not _same_read(first, second):
            return raw
        # Do not train memory on the correction or expose swipe coordinates.
        result = dict(
            raw,
            piles=pairs,
            done_only=second["button"],
            rechecked_done=True,
            rescanned=True,
        )
        result.pop("pair_check")
        result["report"] = report(result)
        return result
    if raw.get("cover_slots"):
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _before_trump(raw, first, second, trump, expected, discarded)
    if raw.get("lead_check") and first and first.get("lead_check"):
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _visible_lead(raw, first, second, trump, discarded)
    if raw.get("done_check") and first and first.get("done_check"):
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _covered_done(raw, first, second, trump, expected, discarded)
    if raw.get("issue") == "hand" and first and first.get("cover_only"):
        second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
        return _shared_cover(raw, first, second, trump, expected, discarded)
    if not _compatible_read(raw, first, trump, expected, attacks or {}):
        if stalled:
            fixed = _faint_hand(image, raw, first, expected, trump, discarded)
            if (
                fixed is raw
                and raw.get("take_check")
                and first
                and first.get("take_check")
            ):
                second = read_table(
                    image, interpolation=cv.INTER_LANCZOS4, ink_margin=12
                )
                return _checked_take(raw, first, second, trump, expected, discarded)
            return fixed
        return raw
    visible = set(first["hand"]) | {c for pair in first["piles"] for c in pair if c}
    if not visible.isdisjoint(discarded):
        return raw
    second = read_table(image, interpolation=cv.INTER_LANCZOS4, ink_margin=12)
    if second and second.get("cover_only"):
        return _shared_cover(raw, second, first, trump, expected, discarded)
    if not _compatible_read(
        raw, second, trump, expected, attacks or {}
    ) or not _same_read(first, second):
        return raw
    first["rescanned"] = True
    if suit_check:
        first["corrected_attack_suit"] = True
    return first


def read_live_table(image, *, trace=None):
    """Primary full-screen reader. Local filter retries use read_table separately."""
    return read_table(image, trace=trace, neural=True)


def read_table(image, *, interpolation=None, ink_margin=0, trace=None, neural=False):
    """Share layout and legality checks between inference, retries and old masks."""
    if (
        cv is None
        or not 1.77 <= image.height / image.width <= 2.30
        or image.width < 324
    ):
        return None
    frame = cv.resize(
        np.asarray(image if image.mode == "RGB" else image.convert("RGB")),
        (486, round(image.height * 486 / image.width)),
        interpolation=cv.INTER_AREA if interpolation is None else interpolation,
    )
    frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
    footer = _footer(frame)
    if footer is None or footer < 730:
        return None
    white = cv.inRange(frame, (201, 201, 201), (255, 255, 255))
    if (frame[footer + 8 : footer + 90, :185].min(axis=2) > 172).mean() < 0.72:
        return None
    # Require a blue/green table and the white game toolbar with three red icons.
    felt = frame[150 : footer - 205, 72:414]
    blue, green, red_channel = cv.split(felt)
    if (cv.subtract(cv.max(blue, green), red_channel) > 42).mean() < 0.24:
        return None
    red, black = _masks(frame)
    if any(
        red[footer + 8 : footer + 82, x : x + 41].sum() < 70 for x in (301, 370, 438)
    ):
        return None
    _remove_rim_flecks(white, footer)
    action = _button(red, footer)
    # Faint rank strokes can fall below the normal red/black thresholds.
    # Never loosen the colour requirements for the action button or toolbar.
    if ink_margin:
        red, black = _masks(frame, ink_margin, ink_margin, red_floor=165 - ink_margin)
    masks = (red, black)
    widths = {}
    zones = runtime.scan(image, footer) if neural else None
    reader = "neural" if zones is not None else "classic"
    targets = {}
    separated = None
    if zones is not None:
        hand = zones["fan"]
        targets = runtime.fan_targets(hand, footer)
    else:
        hand = _read_hand(masks, footer, widths=widths)
        original_hand = hand
        if action in ("take", "lead", "done", "pass") and (
            not hand
            or hand[0][0] > 47
            or hand[-1][0] < 260
            or any(b[0] - a[0] > 65 for a, b in pairwise(hand))
            or any("?" in c for _, _, c in hand)
        ):
            hand = _separate_fan(masks, footer, hand, widths, defence=action == "take")
        separated = hand if hand is not original_hand else None
        if action in ("lead", "take", "done", "pass"):
            hand = _recover_gap(frame, hand, footer, widths=widths)
        if action == "take":
            hand = _reread_large_hand(frame, hand, footer, widths=widths)
    if not hand:
        if action == "ready":
            return {
                "phase": "table",
                "action": "ready",
                "hand": [],
                "piles": [],
                "moves": [],
                "trump": "?",
                "report": "Стол · Кнопка «Готов». Раздача ещё не началась.",
            }
        if action == "lead" and first_visible_card(image):
            return {
                "phase": "table",
                "action": "lead",
                "hand": [],
                "piles": [],
                "moves": [],
                "trump": "?",
                "uncertain": True,
                "report": "Ваш ход · Рука видна, достоинства карт не распознаны.",
            }
        return None
    ink = {}
    # On a 16:9 screen the tops of the player's cards can enter the fixed
    # 636px table scan. Use the same lower edge as the felt check above.
    end = footer - 205
    if zones is not None:
        board = zones["board"]
        piles, complete = _piles(white[:end], board)
    else:
        board, piles, complete = _read_board(
            frame[:end], (red[:end], black[:end]), white[:end], ink=ink
        )
    trump, stock_empty = runtime.read_trump(frame) if zones is not None else ("?", None)
    neural_trump = trump != "?"
    if not neural_trump:
        trump, stock_empty = _trump_and_stock(frame[: footer + 100], masks)
    cards = [c for _, _, c in hand]
    if trace is not None:
        boxes = []
        _piles(white[:end], board, trace=boxes)
        trace.update(
            reader=reader,
            footer=footer,
            fan=hand,
            board=board,
            outlines=boxes,
            geometry_ok=complete,
            unused=[m for m in board if not any(m in box["marks"] for box in boxes)],
        )
    # Several different unreadable cards can have the same placeholder.
    known = [c for c in cards if "?" not in c] + [
        c for _, _, c in board if "?" not in c
    ]
    complete &= action not in ("unknown", "ready")
    # Spacing changes substantially if an obscured index is missing.
    spaced = (
        bool(targets)
        or _spacing_ok(hand)
        or _regular_centers(hand, widths)
        or (
            action in ("take", "wait")
            and _ten_spacing(hand, retry=action == "take" and interpolation is not None)
        )
        or _wide_pair(white, hand, footer)
        or (
            _compact_fan(hand)
            and len(_visible_sources(white, hand, footer))
            == sum("?" not in c for c in cards)
        )
    )
    fan_ok = _hand_covered(white, hand, footer) and (
        len(cards) < 3 or (hand[0][0] <= 54 and hand[-1][0] >= 260)
    )
    transition = (
        action == "lead"
        and piles
        or action == "take"
        and not any(b is None for a, b in piles)
        or action == "done"
        and any(b is None for _, b in piles)
    )
    if transition:
        complete = False
    # A dashed transfer target appears to the right of a single attack.
    transfer = (
        action == "take"
        and len(board) == 1
        and 125 < board[0][0] < 175
        and 180 < cv.countNonZero(white[280:440, 271:390]) < 1900
    )
    pass_layout = complete and action == "pass" and 1 <= len(piles) <= 6
    if trump == "?" or len(piles) > 6 or (action in ("pass", "done") and not piles):
        complete = False
    rechecked = None
    if (
        not complete
        and action == "done"
        and not transition
        and spaced
        and fan_ok
        and trump in tuple(SUITS)
        and isinstance(stock_empty, bool)
    ):
        rechecked = _recheck_done(white[:end], board, piles, cards, trump)
        if rechecked:
            board = rechecked
            complete = True
    if trace is not None:
        trace.update(
            spaced=spaced,
            fan_ok=fan_ok,
            transition=bool(transition),
            visible_sources=_visible_sources(white, hand, footer),
        )
    # Keep partial corners non-playable until checked against this bout.
    unknown = [(x, y) for x, y, c in board if "?" in c]
    suits = ""
    suspect = None
    can_throw = complete and fan_ok and spaced and action in ("done", "pass")
    # A shifted pile can make an overlapped attack look identical to a card
    # still held. Retain geometry only, not a playable duplicate.
    overlap = (
        can_throw
        and not unknown
        and isinstance(stock_empty, bool)
        and all("?" not in c for c in cards)
    )
    attack_check = False
    duplicate_check = None
    repeated = None
    if len(known) != len(set(known)):
        if (
            complete
            and action == "take"
            and fan_ok
            and spaced
            and not unknown
            and isinstance(stock_empty, bool)
            and all("?" not in c for c in cards)
            and len(known) == len(set(known)) + 1
            and len(cards) == len(set(cards)) + 1
            and all(not b or beats(b, a, trump) for a, b in piles)
        ):
            repeated = next(c for c in cards if cards.count(c) == 2)
        if (
            complete
            and action == "take"
            and fan_ok
            and spaced
            and not unknown
            and isinstance(stock_empty, bool)
            and all("?" not in c for c in cards)
            and len(known) == len(set(known)) + 1
            and _visible_sources(white, hand, footer) == cards
        ):
            duplicate_check = _duplicate_defence(white[:end], board, piles, trump)
        attack_check = (
            overlap
            and len(known) == len(set(known)) + 1
            and len(cards) == len(set(cards))
            and any(a in cards and b for a, b in piles)
        )
        complete = False
    elif trump != "?" and any(
        not beats(b, a, trump) for a, b in piles if b and "?" not in a + b
    ):
        # A clear-looking wrong suit used to bypass all partial-board checks.
        # Keep this observation non-playable until checked against our own
        # play history or two matching rescans of the impossible pair.
        if can_throw and not unknown:
            fallback = _suspect_cover(cards, piles, trump)
            if fallback:
                piles, suits, suspect = fallback
            elif overlap:
                attack_check = True
        complete = False
    elif can_throw and len(unknown) == 1:
        suits = cover_suits(cards, piles, trump, ink.get(unknown[0], SUITS))
        attack_check = (
            not suits
            and isinstance(stock_empty, bool)
            and all("?" not in c for c in cards)
            and any(a.count("?") == 1 and b for a, b in piles)
        )
    history_check = (
        complete
        and fan_ok
        and spaced
        and unknown
        and action in ("take", "done", "pass", "wait")
        and isinstance(stock_empty, bool)
        and all("?" not in c for c in cards)
        and all(c != "??" for _, _, c in board)
        and all(
            len({ink.get((x, y), SUITS) for x, y, label in board if label == c}) == 1
            for _, _, c in board
            if c.endswith("?")
        )
    )
    if (
        action == "take"
        and not complete
        and not transition
        and trump in tuple(SUITS)
        and isinstance(stock_empty, bool)
        and spaced
        and fan_ok
        and len(known) == len(set(known))
        and all("?" not in c for c in cards)
        and _covered_indices(white[:end], board, piles, trump)
        and _visible_sources(white, hand, footer) == cards
    ):
        history_check = True
    board_ok = complete and not unknown
    complete = board_ok and fan_ok
    missing = [c for c in cards if "?" in c]
    recoverable = bool(
        complete
        and (spaced or _compact_fan(hand))
        and action in ("lead", "take", "done", "pass")
        and len(missing) == 1
        and missing[0].count("?") == 1
    )
    # When two indices are obscured, support a defence only. A matching
    # confirmed hand and two matching drag decisions are still required.
    defence_gaps = (
        complete
        and spaced
        and action == "take"
        and len(hand) >= 10
        and len(missing) == 2
        and all(c.count("?") == 1 for c in missing)
        and len(_visible_sources(white, hand, footer, include_gaps=True)) == len(hand)
    )
    complete = complete and spaced and not missing
    moves = (
        visible_moves(cards, piles, trump, action, transfer=transfer)
        if complete or suits
        else []
    )
    # A clear board and an isolated visible card prove a legal cover, even
    # when the whole hand cannot be counted. Never expose a Take button here.
    sources = []
    separate = (
        action == "take"
        and not board_ok
        and spaced
        and fan_ok
        and not missing
        and _separate_defence(white, board, piles, cards, trump)
    )
    if (board_ok or separate) and not complete and action == "take":
        sources = _visible_sources(white, hand, footer, separated=hand is separated)
        moves = visible_moves(sources, piles, trump, action)
    if repeated:
        # Both copies are untrusted. Only unambiguous same-suit drags are
        # available. No Take, transfer, or discretionary trump spending.
        sources = [c for c in _visible_sources(white, hand, footer) if c != repeated]
        for a, b in piles:
            if b is None:
                options = [c for c in sources if c[1] == a[1] and beats(c, a, trump)]
                if options:
                    moves.append({"kind": "cover", "target": a, "cards": options})
    cover_only = bool(sources and moves)
    result = {
        "phase": "table",
        "action": action,
        "hand": cards,
        "piles": piles,
        "trump": trump,
        "stock_empty": stock_empty if trump != "?" else None,
        "moves": moves,
        "uncertain": not complete,
    }
    if neural:
        result["reader"] = reader
        result["trump_reader"] = "neural" if neural_trump else "classic"
    if zones is not None:
        # The local diagnostic mask must retain the very same visible indices.
        result["_corners"] = zones
    if suits:
        result["throw_suits"] = suits
    if suspect:
        result["suspect_cover"] = suspect
    if cover_only:
        result["cover_only"] = True
        result["cover_cards"] = sources
        if repeated:
            result["duplicate_hand"] = repeated
        if separate:
            result["isolated_defence"] = True
    if rechecked:
        result["rechecked_done"] = True
    if not complete:
        if action in ("wait", "unknown", "ready"):
            result["issue"] = action
        elif transition:
            result["issue"] = "transition"
        elif trump == "?":
            result["issue"] = "trump"
        elif len(known) != len(set(known)):
            result["issue"] = "duplicate"
        elif not board_ok:
            result["issue"] = "board"
        elif missing:
            result["issue"] = "hand"
        else:
            result["issue"] = "spacing"
    if (
        pass_layout
        and trump == "?"
        and spaced
        and fan_ok
        and not missing
        and not unknown
        and len(known) == len(set(known))
        and _visible_sources(white, hand, footer) == cards
    ):
        result["rank_pass_check"] = [
            round(92 * image.width / 486),
            round((footer + 48) * image.height / frame.shape[0]),
        ]
    if (
        action == "take"
        and board_ok
        and not transfer
        and isinstance(stock_empty, bool)
        and result.get("issue") in ("hand", "spacing")
        and not moves
        and any(b is None for _, b in piles)
        and not visible_moves([c for c in cards if "?" not in c], piles, trump, action)
    ):
        result["take_check"] = [
            round(92 * image.width / 486),
            round((footer + 48) * image.height / frame.shape[0]),
        ]
    if (
        action == "done"
        and transition
        and 1 <= len(piles) <= 6
        and len(unknown) == 1
        and not missing
        and spaced
        and fan_ok
        and trump in tuple(SUITS)
        and isinstance(stock_empty, bool)
        and len(known) == len(set(known))
        and _visible_sources(white, hand, footer) == cards
    ):
        check = _obscured_pair(white[:end], board, piles, cards, trump)
        if check:
            result["pair_check"] = check
    if (
        action == "lead"
        and not complete
        and board_ok
        and not board
        and not piles
        and fan_ok
        and isinstance(stock_empty, bool)
    ):
        # These points alone do not enable a move. Require the same visible
        # source in both local retries, then check it on a fresh capture.
        visible = _visible_sources(white, hand, footer)
        sx, sy = image.width / 486, image.height / frame.shape[0]
        result["lead_check"] = {
            c: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)]
            for x, y, c in hand
            if c in visible
        }
    if (
        action == "take"
        and transition
        and spaced
        and fan_ok
        and 3 <= len(piles) <= 6
        and not missing
        and not unknown
        and piles[-1][1] == "??"
        and trump in tuple(SUITS)
        and isinstance(stock_empty, bool)
        and len(set(cards)) == len(cards)
        and _visible_sources(white, hand, footer) == cards
    ):
        follow = []
        checked, valid = _piles(white[:end], board, follow=follow)
        target = piles[-1][0]
        if (
            valid
            and len(follow) == 1
            and checked == [*piles[:-1], [target, None]]
            and all(b and "?" not in b for _, b in piles[:-1])
        ):
            sx, sy = image.width / 486, image.height / frame.shape[0]
            result["follow_check"] = {
                "target": target,
                "both": follow[0],
                "centers": {
                    c: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)] for x, y, c in hand
                },
                "targets": {
                    c: [round((x + 36) * sx), round((y + 60) * sy)]
                    for x, y, c in board
                    if c == target
                },
            }
    if (
        action == "take"
        and not board_ok
        and spaced
        and fan_ok
        and 2 <= len(piles) <= 6
        and not missing
        and not unknown
        and trump in tuple(SUITS)
        and isinstance(stock_empty, bool)
        and len(known) == len(set(known))
        and not cover_only
        and any(x >= 350 for x, _, _ in board)
        and _visible_sources(white, hand, footer) == cards
    ):
        rim_singles = [] if transition else None
        checked, valid = _piles(
            white[:end], board, edge_defence=True, rim_singles=rim_singles
        )
        singles = [a for a, b in checked if not b]
        if valid and len(singles) == 1 and len(checked) == len(piles):
            target = singles[0]
            sx, sy = image.width / 486, image.height / frame.shape[0]
            result["rim_check" if rim_singles else "edge_check"] = {
                "piles": checked,
                "centers": {
                    c: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)] for x, y, c in hand
                },
                "targets": {
                    c: [round((x + 36) * sx), round((y + 60) * sy)]
                    for x, y, c in board
                    if c == target
                },
            }
    if (
        action == "done"
        and board_ok
        and not complete
        and not missing
        and isinstance(stock_empty, bool)
        and _visible_sources(white, hand, footer) == cards
        and not visible_moves(cards, piles, trump, action)
    ):
        # All attacks are legally covered. No swipe or general button
        # becomes available from this incomplete hand.
        result["done_check"] = [
            round(92 * image.width / 486),
            round((footer + 48) * image.height / frame.shape[0]),
        ]
    result["report"] = report(result)
    if (
        board_ok
        and fan_ok
        and action in ("done", "pass")
        and isinstance(stock_empty, bool)
        and missing == ["??"]
        and _extra_index(hand)
    ):
        # Do not publish a button or drag until the last move accounts for
        # the whole fan and the played card is independently visible.
        sx, sy = image.width / 486, image.height / frame.shape[0]
        result["fan_check"] = {
            "centers": {
                c: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)]
                for x, y, c in hand
                if c != "??"
            },
            "button": [round(92 * sx), round((footer + 48) * sy)],
            "throw_target": _throw_target(frame, sx, sy),
        }
    if (
        action == "pass"
        and not complete
        and fan_ok
        and (
            (trump in tuple(SUITS) and isinstance(stock_empty, bool))
            # Retain geometry only. A visible stock rules out the endgame.
            or (trump == "?" and stock_empty is not False)
        )
        and _pass_candidate(hand, board, piles, board_ok, spaced)
    ):
        # Not a playable position. Only OwnPlays may release this point.
        result["pass_check"] = [
            round(92 * image.width / 486),
            round((footer + 48) * image.height / frame.shape[0]),
        ]
    if (
        complete
        or recoverable
        or suits
        or cover_only
        or defence_gaps
        or attack_check
        or history_check
        or duplicate_check
    ):
        # Locations belong only to this frame. Scale indices, not fixed card slots.
        sx, sy = image.width / 486, image.height / frame.shape[0]
        centers = {
            c: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)]
            for x, y, c in hand
            if "?" not in c and c != repeated
        }
        if _trump_only(result):
            # Slot coordinates are evidence only, never drag an unknown card.
            result["cover_slots"] = [
                [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)] for x, y, _ in hand
            ]
        button = [round(92 * sx), round((footer + 48) * sy)]
        if duplicate_check:
            i, (x, y, target) = duplicate_check
            result["duplicate_check"] = {
                "pair": i,
                "centers": centers,
                "targets": {target: [round((x + 36) * sx), round((y + 60) * sy)]},
            }
            return result
        if history_check:
            # Only this frame supplies touch locations. A repeated partial
            # label has no unique drag target, even if its identity is known.
            result["board_check"] = {
                "centers": centers,
                "button": button,
                "throw_target": _throw_target(frame, sx, sy),
                "transfer": transfer,
                "targets": {
                    c: [round((x + 36) * sx), round((y + 60) * sy)]
                    for x, y, c in board
                    if sum(code == c for _, _, code in board) == 1
                },
                "ink": {c: ink.get((x, y), SUITS) for x, y, c in board if "?" in c},
            }
            if not (attack_check or suits or cover_only):
                return result
        if attack_check:
            result["attack_check"] = {
                "centers": centers,
                "button": button,
                "throw_target": _throw_target(frame, sx, sy),
            }
            if unknown:
                result["attack_check"]["ink"] = ink.get(unknown[0], SUITS)
            return result
        result["centers"] = centers
        if not suits:
            result["targets"] = {
                c: [round((x + 36) * sx), round((y + 60) * sy)] for x, y, c in board
            }
        if defence_gaps:
            result["defence_gaps"] = {
                i: [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)]
                for i, (x, y, c) in enumerate(hand)
                if "?" in c
            }
        elif recoverable:
            # Retain this frame's location separately. The unknown card is
            # not playable unless the current deal can identify it uniquely.
            index = cards.index(missing[0])
            x, y, _ = hand[index]
            result["hand_gap"] = {
                "index": index,
                "point": [round(targets.get((x, y), x + 14) * sx), round((y + 53) * sy)],
                "button": button,
                "transfer": transfer,
            }
        elif complete or suits:
            result["button"] = button
        if any(m["kind"] == "add" for m in moves) or (
            recoverable and action in ("done", "pass")
        ):
            result["throw_target"] = _throw_target(frame, sx, sy)
    return result


SUIT_TEXT = {"C": "♣", "D": "♦", "H": "♥", "S": "♠", "?": "?"}
RANK_TEXT = {"T": "10", "J": "В", "Q": "Д", "K": "К", "A": "Т"}
ACTIONS = {
    "take": "Беру",
    "done": "Бито",
    "pass": "Пас",
    "lead": "Ваш ход",
    "wait": "Нет активной кнопки",
    "unknown": "Кнопка не распознана",
    "ready": "Готов",
}

READ_STATUS = {
    "wait": "Ждём хода",
    "transition": "Сверяю стол после хода",
    "unknown": "Уточняю кнопку хода",
    "trump": "Уточняю козырь",
    "duplicate": "Сверяю повторяющуюся карту",
    "connection_check": "Сверяю стол после обрыва связи",
    "unchanged_after_move": "Стол не изменился после хода",
    "no_safe_move": "Нет подтверждённой цели для хода",
    "lead_changed": "Первый ход изменился на проверочном кадре",
    "confirmation_changed": "Решение изменилось на проверочном кадре",
    "board": "Уточняю карты на столе",
    "hand": "Уточняю карты в руке",
    "spacing": "Проверяю, все ли карты в руке видны",
}


def read_status(state):
    if state.get("action") == "wait":
        return READ_STATUS["wait"]
    return READ_STATUS.get(state.get("issue"), "Перепроверяю расклад")


def _label(code):
    return RANK_TEXT.get(code[0], code[0]) + SUIT_TEXT[code[1]]


def stall_note(state):
    """Only public table cards and the bot's own hand, never OCR text or images."""
    action = ACTIONS.get(state.get("action"), "Ход")
    hand = " ".join(map(_label, state.get("hand", ()))) or "—"
    board = (
        " ".join(
            _label(a) + ("→" + _label(b) if b else "")
            for a, b in state.get("piles", ())
        )
        or "—"
    )
    trump = SUIT_TEXT.get(state.get("trump"), "?")
    return f"{action} · козырь {trump} · рука {hand} · стол {board}"


def cover_label(state, drag):
    """A confirmed drag has exactly one source and one target."""
    card = next(c for c, p in state["centers"].items() if tuple(p) == drag[:2])
    target = next(c for c, p in state["targets"].items() if tuple(p) == drag[2:])
    return f"{_label(card)} против {_label(target)}"


def report(result):
    button = ACTIONS[result["action"]]
    pairs = [_label(a) + (" → " + _label(b) if b else "") for a, b in result["piles"]]
    lines = [
        f"{button}  ·  Козырь {SUIT_TEXT[result['trump']]}",
        "Рука   " + "  ".join(map(_label, result["hand"])),
        "Стол   " + ("   /   ".join(pairs) if pairs else "пуст"),
    ]
    if result.get("restored_card"):
        lines.append(
            "По истории руки восстановлена карта " + _label(result["restored_card"])
        )
    if result.get("restored_sources"):
        lines.append(
            "Для защиты сверены по истории "
            + " ".join(_label(c) for c in result["restored_sources"])
        )
    if result.get("suspect_cover") and result.get("throw_suits"):
        lines.append("Сверяю масть защиты по цвету и правилам на следующем кадре.")
    elif result.get("throw_suits"):
        symbols = " или ".join(SUIT_TEXT[s] for s in result["throw_suits"])
        lines.append(
            f"Для подкидывания проверяю возможную масть карты защиты ({symbols})."
        )
    elif result.get("duplicate_hand"):
        lines.append(
            "Повтор карты в руке. Защищаюсь картой той же масти из проверенных позиций."
        )
    elif result.get("rechecked_done"):
        lines.append("Пары повторно проверены по контурам карт.")
    elif result.get("isolated_defence"):
        lines.append(
            "Соседняя пара неясна. Можно отбиться только на отдельно лежащей карте."
        )
    elif result.get("cover_only"):
        lines.append(
            "Рука видна частично. Для защиты доступны только распознанные карты."
        )
    elif result.get("lead_cards") and result["uncertain"]:
        lines.append("Рука видна частично. Для первого хода сверяю видимые карты.")
    elif result.get("pass_only"):
        lines.append("Для паса сверяю оставшиеся карты с предыдущим ходом.")
    elif result.get("take_only"):
        lines.append("Сверяю «Беру» на двух кадрах после повторной проверки руки.")
    elif result.get("done_only"):
        lines.append("Все карты на столе побиты. Рука видна частично, сверяю «Бито».")
    elif result["uncertain"]:
        lines.append(read_status(result))
    elif result["action"] == "take" and not result["moves"]:
        lines.append("Подходящих карт для защиты не видно.")
    for move in result["moves"]:
        kind = move["kind"]
        title = {
            "lead": "Начать",
            "add": "По рангу для подброса",
            "transfer": "Возможный перевод",
            "cover": "Побить",
        }[kind]
        if kind == "cover":
            title += " " + _label(move["target"])
        lines.append(title + "   " + "  ".join(map(_label, move["cards"])))
    if any(m["kind"] in ("add", "transfer") for m in result["moves"]):
        lines.append("Проверьте режим и лимит карт у соперника.")
    return "\n".join(lines)


def main():
    """Inspect one offline screenshot/video frame or one VSPhone screen. No actions."""
    import argparse
    from pathlib import Path

    from PIL import Image

    parser = argparse.ArgumentParser(description="Трефа · Проверка игрового стола")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--vsphone", action="store_true", help="Один кадр с единственного телефона"
    )
    source.add_argument(
        "--file", type=Path, help="Снимок экрана или локальная видеозапись"
    )
    parser.add_argument(
        "--at", type=float, default=0, help="Время в секундах от начала видео"
    )
    args = parser.parse_args()
    if cv is None:
        parser.error("Для распознавания нужны opencv-python-headless и numpy.")
    if args.vsphone:
        import accounts
        import services
        from vault import VaultError, WindowsVault

        try:
            services.KEYS.update(accounts.load(WindowsVault(), "VSPhone"))
        except VaultError:
            parser.error("Не удалось загрузить доступ к VSPhone из Windows.")
        print(services.check_service("game"))
        return
    if not args.file.is_file():
        parser.error("Файл не найден.")
    if args.file.suffix.lower() in (".mp4", ".webm", ".mkv", ".mov", ".avi"):
        import math

        if not math.isfinite(args.at) or args.at < 0:
            parser.error("Укажите неотрицательное время в секундах.")
        cap = cv.VideoCapture(str(args.file.resolve()))
        try:
            cap.set(cv.CAP_PROP_POS_MSEC, args.at * 1000)
            ok, frame = cap.read()
            if not ok:
                parser.error("Не удалось прочитать кадр в это время.")
            result = read_live_table(Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB)))
        finally:
            cap.release()
    else:
        with Image.open(args.file) as image:
            result = read_live_table(image)
    print(result["report"] if result else "Стол не распознан.")


if __name__ == "__main__":
    main()
