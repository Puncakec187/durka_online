"""Generate controlled overlaps using real symbols from one game split at a time."""

import argparse
from pathlib import Path

import numpy as np

from .corners import CARDS


def compose(data, fold, amount, seed):
    rng = np.random.default_rng(seed)
    ids = np.flatnonzero((data["fold"] == fold) & (data["n"] >= 3) & (data["n"] <= 7))
    pos = data["i"][ids] / (data["n"][ids] - 1)
    groups = {}
    for i in range(13):
        for j in range(36):
            candidates = np.where(data["y"][ids] == j)[0]
            if len(candidates):
                distance = abs(pos[candidates] - i / 12)
                groups[i, j] = ids[candidates[distance <= distance.min() + 0.16]]
    ink = np.zeros((amount, 2, 128, 244), dtype=np.uint8)
    xy = np.full((amount, 24, 2), -100.0, np.float32)
    crops = []
    targets = []
    lengths = []
    yy = np.arange(72)[:, None] - 24
    for b in range(amount):
        n = int(rng.integers(10, 17))
        labels = rng.choice(36, n, replace=False)
        # Sort the cards by suit and rank, randomly choosing the last suit.
        suits = np.roll(np.array([3, 0, 2, 1]), rng.integers(4)).tolist()
        labels = sorted(labels, key=lambda j: (suits.index(j % 4), j // 4))
        for i, j in enumerate(labels):
            q = i / (n - 1)
            k = rng.choice(groups[round(q * 12), j])
            tile = data["X"][k]
            mid = 13 + 3.5 * (CARDS[j][0] == "T")
            tilt = (0.5 - q) * 0.19
            x = round(18 + q * 190 + rng.uniform(-0.45, 0.45) - mid + 8)
            y = round(17 + 22 * (1 - q) ** 1.65 + rng.uniform(-0.7, 0.7))
            xy[b, i] = x, y
            u, v = x - 8, y - 4
            edge = mid - 10.6 + tilt * yy + rng.uniform(-0.8, 0.8)
            mask = np.arange(32)[None, :] >= edge
            layer = ink[b, :, v : v + 72, u : u + 32]
            np.copyto(layer, tile, where=mask[None])
        for i, j in enumerate(labels):
            u, v = xy[b, i].astype(int) - [8, 4]
            crops.append(ink[b, :, v : v + 72, u : u + 32])
            targets.append(j)
            lengths.append(n)
    return {
        "X": np.stack(crops),
        "y": np.array(targets),
        "n": np.array(lengths),
        "ink": ink.max(1),
        "xy": xy,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.data, allow_pickle=False) as archive:
        arrays = dict(archive)
    for f, amount in [(2, 720), (1, 100)]:
        batch = compose(arrays, f, amount, 619 + f)
        print(f, len(batch["X"]))
        np.savez(args.out / f"overlap{f}.npz", **batch)
