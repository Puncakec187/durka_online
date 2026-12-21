"""Run a paired offline test, never a game. External screenshots are optional."""

import argparse
from pathlib import Path

import numpy as np

from .corners import CARDS
from .predict import Reader
from .v2 import CornerReader


def test_set(path):
    d = dict(np.load(path, allow_pickle=False))
    labels = dict(
        line.split()
        for line in Path(__file__).with_name("review.tsv").read_text().splitlines()
    )
    mask = np.isin(d["key"], list(labels))
    if mask.sum() != len(labels) or not np.all(d["fold"][mask] == 0):
        raise ValueError("Missing or leaked test set")
    for field in ("game", "key"):
        if set(d[field][mask]) & set(d[field][d["fold"] != 0]):
            raise ValueError("Data leakage")
    truth = np.array([labels[k] for k in d["key"][mask]])
    if set(truth) != set(CARDS):
        raise ValueError("Incomplete test set")
    hand = d["zone"][mask] == "fan"
    large = hand & (d["size"][mask] >= 10)
    return d["X"][mask], truth, hand, large


def shift(x, dx, dy):
    # Reposition symbols inside the same crop, with a blank margin and no wraparound.
    p = np.pad(x, ((0, 0), (0, 0), (2, 2), (3, 3)))
    return p[:, :, 2 - dy : 74 - dy, 3 - dx : 35 - dx]


def report(reader, x, y, groups):
    best = np.array([c for c, _ in Reader.predict(reader, x, threshold=0.0)])
    output = np.array([c for c, _ in reader.predict(x)])
    for name, m in groups.items():
        print(
            name,
            int(m.sum()),
            int(sum((best == y) & m)),
            int(sum((output == y) & m)),
            int(sum((output != y) & (output != "??") & m)),
            int(sum((output == "??") & m)),
        )


def benchmark(path):
    x, y, hand, large = test_set(path)
    shifted = np.concatenate([shift(x, dx, dy) for dx in [-3, 3] for dy in [-2, 2]])
    blank = np.tile(x, (3, 1, 1, 1))
    n = len(x)
    blank[:n, :, :43, :] = 0
    blank[n : n * 2, :, 43:, :] = 0
    blank[n * 2 :, :, :, 2:21] = 0
    for reader in [Reader(), CornerReader()]:
        print(type(reader).__name__, "n top1 correct wrong rejected")
        report(
            reader,
            x,
            y,
            {"all": np.ones(n, bool), "hand": hand, "board": ~hand, "large": large},
        )
        report(reader, shifted, np.tile(y, 4), {"shifted": np.ones(n * 4, bool)})
        print(
            "blank controls accepted",
            sum(c != "??" for c, _ in reader.predict(blank)),
            "/",
            len(blank),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    benchmark(p.parse_args().data)
