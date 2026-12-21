"""Compare against separately reviewed corner labels."""

import sys
import time
from pathlib import Path

import numpy as np

from .corners import CARDS
from .predict import Reader


def evaluate(path):
    d = dict(np.load(path, allow_pickle=False))
    labels = dict(
        line.split()
        for line in Path(__file__).with_name("review.tsv").read_text().splitlines()
    )
    mask = np.isin(d["key"], list(labels))
    if mask.sum() != len(labels) or not np.all(d["fold"][mask] == 0):
        raise ValueError("Evaluation requires the original held-out set")
    for field in ("game", "key"):
        if set(d[field][mask]) & set(d[field][d["fold"] != 0]):
            raise ValueError("Data leakage")
    truth = np.array([labels[k] for k in d["key"][mask]])
    assert set(truth) == set(CARDS)
    x = d["X"][mask]
    net = Reader()
    assert net.predict([]) == [] and net.predict(np.zeros_like(x[:1]))[0][0] == "??"
    labels_raw = np.array([label for label, _ in net.predict(x, threshold=0)])
    filtered = net.predict(x)
    sure = np.array([label != "??" for label, _ in filtered])
    hit = labels_raw == truth
    hand = d["zone"][mask] == "fan"
    for name, m in [
        ("all", np.ones(len(hit), bool)),
        ("hand", hand),
        ("table", ~hand),
        ("large", hand & (d["size"][mask] >= 10)),
        ("unlabelled", d["y"][mask] == "??"),
    ]:
        print(
            name,
            "total",
            m.sum(),
            "correct",
            sum(hit & m),
            "accepted",
            sum(sure & m),
            "wrong accepted",
            sum(sure & m & ~hit),
        )
    for i in np.flatnonzero(~hit):
        print(d["key"][mask][i], truth[i], filtered[i], labels_raw[i])
    batch = x[:12]
    timings = []
    for i in range(110):
        start = time.perf_counter()
        net.predict(batch)
        if i >= 10:
            timings.append((time.perf_counter() - start) * 1000)
    print("12 CPU median/p95 ms", np.percentile(timings, [50, 95]))


if __name__ == "__main__":
    evaluate(sys.argv[1])
