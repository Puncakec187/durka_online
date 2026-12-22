"""Shared immutable CPU inference sessions. Image data stays local to one scan."""

import logging
import os
import threading
import time
from itertools import pairwise

_log = logging.getLogger(__name__)


def _version():
    mode = os.environ.get("TREFA_VISION")
    return mode if mode in ("classic", "v3") else "v4"


def _load():
    from .v3 import FullVision

    return FullVision(version=_version())


def _load_trump():
    from .trump import TrumpReader

    return TrumpReader()


class Session:
    def __init__(self, load):
        self.lock = threading.Lock()
        self.load = load
        self.model = None
        self.retry_at = 0.0

    def run(self, infer):
        if _version() == "classic":
            return None
        try:
            with self.lock:
                if time.monotonic() < self.retry_at:
                    return None
                if self.model is None:
                    self.model = self.load()
                model = self.model
            # ONNX Runtime supports concurrent inference on separate phone frames.
            return infer(model)
        except Exception as exc:  # noqa: BLE001 - native inference errors must not stop phones
            with self.lock:
                if time.monotonic() >= self.retry_at:
                    self.model = None
                    self.retry_at = time.monotonic() + 60
                    _log.warning(
                        "%s failed (%s), using classic for 60s",
                        self.load.__name__,
                        type(exc).__name__,
                    )
            return None


cards = Session(_load)
stock = Session(_load_trump)


def scan(image, footer):
    """Return both zones from one image, or None on a runtime failure only."""

    def infer(model):
        zones = {"fan": [], "board": []}
        for m in model.scan(image, footer=footer):
            zones[m.zone].append((round(m.x), round(m.y), m.card))
        return zones

    return cards.run(infer)


def read_trump(frame):
    return stock.run(lambda model: model.read(frame)) or ("?", None)


def fan_targets(hand, footer):
    """Touch inside each exposed strip, not at a fixed offset into its neighbour."""
    n = len(hand)
    if not 8 <= n <= 16 or len({c for _, _, c in hand}) != n:
        return {}
    if any("?" in c for _, _, c in hand):
        return {}
    # On a 1080 x 2340 capture the fan sits about 15 logical pixels higher
    # relative to the toolbar. Normalize the reference for the two height
    # checks only. Keep the actual landmarks and the drag coordinates intact.
    if (
        _version() == "v4" and footer == 953
        and 171 <= footer - hand[0][1] <= 180
        and 219 <= footer - hand[-1][1] <= 226
    ):
        footer -= 15
    # A ten starts further left than a single glyph. Fit the full set of
    # indices to one line in x. A missing slot or a moving card breaks the fit.
    xs = [x + 8 * (c[0] == "T") for x, _, c in hand]
    mid = (n - 1) / 2
    pitch = sum((i - mid) * x for i, x in enumerate(xs)) / sum(
        (i - mid) ** 2 for i in range(n)
    )
    left = sum(xs) / n - pitch * mid
    if not (
        10 <= xs[0] <= 30
        and 370 <= xs[-1] <= 420
        and 24 <= pitch <= 56
        and 150 <= footer - hand[0][1] <= 176
        and 193 <= footer - hand[-1][1] <= 218
        and all(abs(x - (left + i * pitch)) <= 8 for i, x in enumerate(xs))
        and all(
            x2 - x1 >= 19 and -15 <= y2 - y1 <= 4
            for (x1, y1, _), (x2, y2, _) in pairwise(hand)
        )
    ):
        return {}
    # At the drag height the outer cards tilt inward. Use a central point in
    # the visible part of each card, with a larger margin on the final card.
    result = {}
    for i, (x, y, _) in enumerate(hand):
        tilt = 5 * (1 - i / mid)
        point = round(left + pitch * (i + 0.5) - 16 + tilt)
        if i == n - 1:
            point = x + 14
        if not x - 8 <= point <= x + 30:
            return {}
        result[x, y] = point
    return result
