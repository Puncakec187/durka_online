"""Measure exact ordered hands, grouped separately by distinct deal and by frame."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .full_dataset import manifest, read_image
from .scan import Vision
from .v3 import FullVision


def evaluate(folder, review, reference):
    samples = manifest(review)
    rows = manifest(reference)
    for field in ("game", "key", "signature"):
        if {s[field] for s in samples} & {s[field] for s in rows if s["fold"] != 0}:
            raise ValueError("Evaluation overlaps development data")
    if any(s["source"] != "review" or s["fold"] != 0 for s in samples):
        raise ValueError("Expected manually reviewed controls")
    models = [Vision(), FullVision()]
    results = defaultdict(list)
    times = [[], []]
    for s in samples:
        key = (s["game"], tuple(s["hand"]))
        with read_image(folder, s) as im:
            trial = []
            for j, net in enumerate(models):
                start = perf_counter()
                marks = net.scan(im)
                times[j].append(1000 * (perf_counter() - start))
                trial.append([m.card for m in marks if m.zone == "fan"])
            results[key].append(trial)
    for group in sorted({len(hand) for _, hand in results}):
        matched = [
            (list(hand), entries)
            for (_, hand), entries in results.items()
            if len(hand) == group
        ]
        frames = [(label, trial) for label, entries in matched for trial in entries]
        print(
            "size",
            group,
            "hands",
            len(matched),
            "all frames right",
            [
                sum(all(t[j] == label for t in entries) for label, entries in matched)
                for j in range(2)
            ],
            "frames",
            len(frames),
            "correct",
            [sum(t[j] == label for label, t in frames) for j in range(2)],
        )
    for (game, hand), entries in results.items():
        wrong = {tuple(t[1]) for t in entries if t[1] != list(hand)}
        if wrong:
            print("V3 discrepancy", game, "target", *hand, "read", sorted(wrong)[:2])
    print(
        "scan latency ms median/p95",
        np.percentile(np.asarray(times)[:, 3:], [50, 95], axis=1).T.round(2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("index", type=Path)
    args = p.parse_args()
    evaluate(args.folder, args.review, args.index)
