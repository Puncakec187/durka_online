"""Artificial fan overlap test. Never use as a live win or accuracy estimate."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .benchmark_v2 import test_set
from .corners import CARDS
from .scan import Vision


def glyphs(path):
    # Extract clean, nearly upright individual symbols from reserved examples only.
    images, labels, _, _ = test_set(path)
    choices = {}
    for crop, code in zip(images, labels):
        ink = crop[int(code[1] in "DH")]
        _, ids, stats, centers = cv2.connectedComponentsWithStats(
            (ink >= 120).astype(np.uint8)
        )
        tops = [
            k
            for k, (x, y, w, h, _) in enumerate(stats)
            if k and 36 <= h <= 44 and y < 8 and 5 < centers[k][0] < 22
        ]
        suits = [
            k
            for k, (x, y, w, h, _) in enumerate(stats)
            if k
            and 16 <= w <= 23
            and 16 <= h <= 27
            and 44 <= y
            and 5 < centers[k][0] < 22
        ]
        if len(tops) != (2 if code[0] == "T" else 1) or len(suits) != 1:
            continue
        for symbol, group in [(code[0], tops), (code[1], suits)]:
            active = np.isin(ids, group)
            rows, cols = np.where(active)
            cx = (cols.min() + cols.max()) / 2
            y0 = rows.min()
            w, h = np.ptp(cols) + 1, np.ptp(rows) + 1
            shape = ink[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1].copy()
            shape[~active[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]] = 0
            error = (
                abs(centers[suits[0]][0] - centers[tops[-1]][0])
                if code[0] != "T"
                else abs(centers[suits[0]][0] - cx)
            )
            if symbol in "CDHS":
                error = (
                    abs(w - 20)
                    + abs(h - {"C": 23, "D": 21, "H": 19, "S": 25}[symbol])
                    + 0.1 * error
                )
            else:
                error += abs(y0 - 4) * 0.5 + abs(h - 40) * 0.3
            if symbol not in choices or error < choices[symbol][0]:
                choices[symbol] = (error, shape)
    if len(choices) != 13:
        raise ValueError("Missing symbol")
    return {k: v for k, (_, v) in choices.items()}


def build(icons, cards, rng):
    # Approximate the observed portrait fan arc. The next card occludes its neighbour.
    canvas = np.full((999, 486, 3), (80, 114, 148), np.uint8)
    for i, card in enumerate(cards):
        q = i / (len(cards) - 1)
        x = 28 + 382 * q + rng.uniform(-1, 1)
        y = 694 + 44 * (1 - q) ** 1.62 + rng.uniform(-1, 1)
        angle = (0.12 - 0.24 * q) + rng.uniform(-0.01, 0.01)
        tile = np.full((100, 84, 3), 249, np.uint8)
        rgb = np.array([235, 43, 46] if card[1] in "HD" else [22, 23, 26])
        for symbol, top in [(card[0], 5), (card[1], 47)]:
            glyph = icons[symbol]
            h, w = glyph.shape
            u = 11 - w // 2
            tile[top : top + h, u : u + w] = (
                249 + (rgb - 249) * (glyph[:, :, None] / 255)
            ).astype(np.uint8)
        mat = np.array(
            [[2, 2 * angle, x - 22 - 10 * angle], [-2 * angle, 2, y - 10 + 22 * angle]]
        )
        cv2.warpAffine(
            tile, mat, (486, 999), dst=canvas, borderMode=cv2.BORDER_TRANSPARENT
        )
    return Image.fromarray(canvas)


def check(path, count):
    rng = np.random.default_rng(815)
    icons = glyphs(path)
    vision = Vision()
    print("cards complete_hands hands with_wrong_label hands_with_missing_or_unknown")
    for n in [10, 11, 12, 13, 14, 15, 16]:
        complete = wrong = missing = 0
        for _ in range(count):
            cards = sorted(
                rng.choice(CARDS, n, replace=False).tolist(),
                key=lambda c: ("SCHD".index(c[1]), CARDS.index(c)),
            )
            with build(icons, cards, rng) as image:
                result = [m.card for m in vision.scan(image) if m.zone == "fan"]
            complete += int(result == cards)
            wrong += int(any(c != "??" and c not in cards for c in result))
            missing += int(len(result) < n or "??" in result)
        print(n, complete, count, wrong, missing)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--count", type=int, default=40)
    args = p.parse_args()
    check(args.data, args.count)
