"""Reconstruct weak labels only from Trefa masked diagnostic archives."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

import table_snapshot
import table_view

from .corners import CARDS, corner


def extract(folder):
    for path in sorted(Path(folder).rglob("*.zip")):
        with zipfile.ZipFile(path) as z:
            if "report.json" not in z.namelist():
                continue
            log = json.loads(z.read("report.json"))
            if not log.get("game_started"):
                continue
            game = hashlib.sha256(
                str((log["phone"], log["game_started"])).encode()
            ).hexdigest()[:16]
            for f in log["frames"]:
                if not f.get("image"):
                    continue
                with table_snapshot.decode(z.read(f["image"])) as im:
                    trace = {}
                    table_view.read_table(im, trace=trace)
                    st = f["state"]
                    zones = {
                        "fan": st.get("hand") or [],
                        "board": [c for pair in st.get("piles") or [] for c in pair],
                    }
                    for zone, cards in zones.items():
                        for x, y, c in trace.get(zone, []):
                            valid = (
                                c in CARDS
                                and cards.count(c) == 1
                                and (zones["fan"] + zones["board"]).count(c) == 1
                            )
                            crop = corner(im, x, y, zone)
                            yield (
                                crop,
                                c if valid else "??",
                                game,
                                zone,
                                len(zones["fan"]),
                                bool(st.get("uncertain")),
                                hashlib.sha256(crop.tobytes()).hexdigest()[:20],
                            )


def build(folder, dest):
    rows = list(extract(folder))
    if not rows:
        raise ValueError("No Trefa corners found")
    data = dict(
        zip(
            ("X", "y", "game", "zone", "size", "uncertain", "key"),
            map(np.asarray, zip(*rows)),
        )
    )
    # Fixed disjoint games. Quarantine identical crops that occur in multiple folds.
    games = sorted(set(data["game"]))
    fixed = dict(
        line.split()
        for line in Path(__file__).with_name("games.tsv").read_text().splitlines()
    )
    fold = np.array(
        [int(fixed[g]) if g in fixed else min(int(g, 16) % 6, 2) for g in data["game"]]
    )
    held = {
        line.split()[0]
        for line in Path(__file__).with_name("review.tsv").read_text().splitlines()
    }
    used = set()
    keep = []
    for i in np.argsort(fold, kind="stable"):
        k = data["key"][i]
        if k not in used and (fold[i] == 0 or k not in held):
            used.add(k)
            keep.append(i)
    print(len(games), "games,", len(rows), "corners")
    ds = {k: a[keep] for k, a in data.items()}
    ds["fold"] = fold[keep]
    for f in range(3):
        m = ds["fold"] == f
        print(
            f,
            m.sum(),
            "labelled",
            sum(m & (ds["y"] != "??")),
            "hand",
            sum(m & (ds["zone"] == "fan")),
        )
    np.savez_compressed(dest, **ds)


if __name__ == "__main__":
    build(*sys.argv[1:])
