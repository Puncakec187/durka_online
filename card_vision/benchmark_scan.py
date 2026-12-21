"""Evaluate the complete reader on archived games. Old traces serve as references only."""

import hashlib
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

import table_snapshot
import table_view

from .corners import corner
from .scan import Vision

DIR = Path(__file__).resolve().parent


def match(old, new, scale):
    edges = []
    for i, (u, v, _) in enumerate(old):
        for j, t in enumerate(new):
            distance = max(abs(u - t.x), abs(v - t.y)) / scale
            if distance <= 4:
                edges.append((distance, i, j))
    chosen = {}
    used = set()
    for _, i, j in sorted(edges):
        if i not in chosen and j not in used:
            chosen[i] = j
            used.add(j)
    return chosen


def benchmark(folder):
    net = Vision()
    folds = dict(line.split() for line in (DIR / "games.tsv").read_text().splitlines())
    labels = dict(
        line.split() for line in (DIR / "review.tsv").read_text().splitlines()
    )
    timings = []
    totals = Counter()
    records = []
    seen = set()
    for path in sorted(Path(folder).rglob("*.zip")):
        with zipfile.ZipFile(path) as z:
            if "report.json" not in z.namelist():
                continue
            log = json.loads(z.read("report.json"))
            g = hashlib.sha256(
                str((log["phone"], log["game_started"])).encode()
            ).hexdigest()[:16]
            if folds.get(g) != "0":
                continue
            for frame in log["frames"]:
                if not frame.get("image"):
                    continue
                with table_snapshot.decode(z.read(frame["image"])) as im:
                    start = time.perf_counter()
                    found = net.scan(im)
                    timings.append((time.perf_counter() - start) * 1000)
                    trace = {}
                    table_view.read_table(im, trace=trace)
                    for zone in ("board", "fan"):
                        targets = trace.get(zone, [])
                        proposed = [m for m in found if m.zone == zone]
                        pairs = match(targets, proposed, 1 if zone == "board" else 2)
                        totals[zone + "_targets"] += len(targets)
                        totals[zone + "_matched"] += len(pairs)
                        totals[zone + "_extra"] += len(proposed) - len(pairs)
                        for i, (x, y, _) in enumerate(targets):
                            k = hashlib.sha256(
                                corner(im, x, y, zone).tobytes()
                            ).hexdigest()[:20]
                            if k not in labels or k in seen:
                                continue
                            seen.add(k)
                            if i not in pairs:
                                status = "miss"
                            else:
                                code = proposed[pairs[i]].card
                                status = (
                                    "correct"
                                    if code == labels[k]
                                    else "unknown"
                                    if code == "??"
                                    else "wrong"
                                )
                            records.append((k, zone, status))
    print("frames", len(timings), dict(totals))
    print(
        "reviewed",
        len(records),
        "of",
        len(labels),
        dict(Counter((z, s) for _, z, s in records)),
    )
    print("discrepancies", [(k, z, s) for k, z, s in records if s != "correct"][:12])
    if len(timings) > 3:
        print("warm CPU median and p95 ms", np.percentile(timings[3:], [50, 95]))
    if set(labels) != seen:
        raise ValueError("Incomplete held-out archives")


if __name__ == "__main__":
    benchmark(sys.argv[1])
