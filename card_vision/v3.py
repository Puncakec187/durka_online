"""CPU reader for hands and board. No bot or network calls."""

from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np

from .corners import corner
from .locator import Locator, peaks, region
from .scan import Mark
from .v2 import CornerReader


def clipped(image, x, y, zone):
    """Outside the viewport Pillow pads black. Never treat padding as ink."""
    tile = corner(image, x, y, zone)
    step = 2 if zone == "fan" else 1
    bottom = image.height * 486 / image.width
    for axis, lo, hi in (
        (2, 8 - x / step, 8 + (486 - x) / step),
        (1, 4 - y / step, 4 + (bottom - y) / step),
    ):
        if lo > 0 or hi < tile.shape[axis]:
            centers = np.arange(tile.shape[axis]) + 0.5
            np.moveaxis(tile, axis, 0)[(centers < lo) | (centers >= hi)] = 0
    return tile


def fill_gaps(locator, ink, primary):
    """Require repeat detections in a gap. Do not infer a card from spacing alone."""
    if len(primary) < 7:
        return []
    step = np.median(np.diff([p[0] for p in primary]))
    gaps = [(a, b) for a, b in pairwise(primary) if b[0] - a[0] > 1.45 * step]
    if not gaps:
        return []
    shifts = ((2, 0), (0, 2), (2, 2))
    batch = np.zeros((len(shifts), 1, *ink.shape), np.float32)
    for j, (dx, dy) in enumerate(shifts):
        batch[j, 0, dy:, dx:] = ink[: ink.shape[0] - dy, : ink.shape[1] - dx] / 255.0
    shifted = locator.session.run(None, {"ink": batch})[0][:, 0]
    maps = [
        [(x - dx, y - dy, p) for x, y, p in peaks(h)]
        for h, (dx, dy) in zip(shifted, shifts)
    ]
    extra = []
    for (x0, y0, _), (x1, y1, _) in gaps:
        votes = []
        for points in maps:
            matches = [
                (x, y, p)
                for x, y, p in points
                if x0 + 7 < x < x1 - 7
                and abs(y - (y0 + (x - x0) * (y1 - y0) / (x1 - x0))) < 4
            ]
            if len(matches) == 1:
                votes.append(matches[0])
        if len(votes) >= 2 and np.ptp(votes, axis=0)[:2].max() <= 3:
            extra.append(tuple(map(float, np.mean(votes, axis=0))))
    return extra


def retry(image, reader, x, y, zone="fan"):
    """Recheck a doubtful glyph at offsets smaller than the detector stride."""
    shifts = (-2, 0, 2) if zone == "fan" else range(-2, 3)
    rows = range(-4, 5, 2) if zone == "fan" else range(-3, 4)
    variants = [clipped(image, x + dx, y + dy, zone) for dx in shifts for dy in rows]
    votes = [(c, q) for c, q in reader.predict(variants) if c != "??"]
    if len(votes) < 5 or len({c for c, _ in votes}) != 1:
        return "??", 0.0
    return votes[0][0], float(np.median([q for _, q in votes]))


def dense(points):
    """Regular, tightly spaced landmarks. Sparse and moving fans stay on V2."""
    if len(points) < 9:
        return False
    xs, ys, _ = np.asarray(points).T
    return bool(
        np.median(np.diff(xs)) <= 26 and np.ptp(ys) < 36 and np.max(np.diff(ys)) <= 4
    )


class FullVision:
    def __init__(self, models=None):
        if models is None:
            models = Path(__file__).parent
        self.zones = {
            "board": (Locator(), CornerReader()),
            "fan": (
                Locator(models / "finder_v3.onnx"),
                CornerReader(models / "hand_v3.onnx"),
            ),
        }

    def scan(self, image, *, footer=None):
        if not (image.width >= 240 and 1.5 <= image.height / image.width <= 2.4):
            raise ValueError("Expected a portrait game viewport")
        output = []
        for zone, (locator, reader) in self.zones.items():
            ink, top, s = region(image, zone)
            feed = {"ink": ink[None, None].astype(np.float32) / 255}
            heat = locator.session.run(None, feed)[0][0, 0]
            raw = peaks(heat)
            specialist = zone == "fan" and dense(raw)
            if zone == "fan" and not specialist:
                locator, reader = self.zones["board"]
                raw = peaks(locator.session.run(None, feed)[0][0, 0])
            extra = fill_gaps(locator, ink, raw) if specialist else []
            if footer is not None:
                # Exclude stock, opposing card backs, toolbar and moving cards
                # outside these zones BEFORE checking for duplicate identities.
                def inside(point, s=s, top=top, zone=zone):
                    x = round(point[0] * s)
                    y = round(point[1] * s + top)
                    if zone == "board":
                        return 47 <= x <= 430 and 170 <= y < min(636, footer - 205)
                    return 0 <= x <= 456 and footer - 240 <= y <= footer - 110

                raw = [pt for pt in raw if inside(pt)]
                extra = [pt for pt in extra if inside(pt)]
            points = [(x * s, y * s + top, p) for x, y, p in raw + extra]
            tiles = [clipped(image, x, y, zone) for x, y, _ in points]
            labels = reader.predict(tiles)
            found = []
            for i, ((x, y, p), (c, q)) in enumerate(zip(points, labels)):
                if (specialist and (c == "??" or i >= len(raw))) or (
                    footer is not None and zone == "board" and c == "??"
                ):
                    checked, quality = retry(image, reader, x, y, zone)
                    if c != "??" and checked != c:
                        checked, quality = "??", 0.0
                    c, q = checked, quality
                if i < len(raw) or c != "??":
                    found.append(Mark(zone, x, y, c, p, q))
            output.extend(sorted(found, key=lambda m: m.x))
        counts = Counter(m.card for m in output)
        return [
            m
            if counts[m.card] == 1
            else Mark(m.zone, m.x, m.y, "??", m.location_score, 0.0)
            for m in output
        ]
