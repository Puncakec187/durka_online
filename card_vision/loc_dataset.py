"""Build region images with pseudo-landmarks from masked archives only."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

import table_snapshot
import table_view

from .locator import ZONES, region


def build(folder, dest):
    folds = dict(
        line.split()
        for line in Path(__file__).with_name("games.tsv").read_text().splitlines()
    )
    rows = {k: [] for k in ZONES}
    for path in sorted(Path(folder).rglob("*.zip")):
        with zipfile.ZipFile(path) as z:
            if "report.json" not in z.namelist():
                continue
            log = json.loads(z.read("report.json"))
            g = hashlib.sha256(
                str((log["phone"], log["game_started"])).encode()
            ).hexdigest()[:16]
            if g not in folds:
                continue
            for f in log["frames"]:
                if not f.get("image"):
                    continue
                with table_snapshot.decode(z.read(f["image"])) as im:
                    trace = {}
                    table_view.read_table(im, trace=trace)
                    for zone in ZONES:
                        ink, offset, scale = region(im, zone)
                        marks = np.full((24, 2), -100.0, np.float32)
                        for i, (x, y, _) in enumerate(trace.get(zone, [])):
                            marks[i] = [x / scale, (y - offset) / scale]
                        rows[zone].append(
                            (
                                int(folds[g]),
                                g,
                                hashlib.sha256(ink.tobytes()).hexdigest(),
                                ink,
                                marks,
                            )
                        )
    out = {}
    for zone, items in rows.items():
        seen = set()
        keep = []
        for row in sorted(items, key=lambda r: r[0]):
            if row[2] not in seen:
                keep.append(row)
                seen.add(row[2])
        for name, value in zip(("fold", "game", "key", "ink", "marks"), zip(*keep)):
            out[zone + "_" + name] = np.asarray(value)
        folds = out[zone + "_fold"]
        marks = out[zone + "_marks"]
        print(
            zone,
            out[zone + "_ink"].shape,
            [
                (int((folds == i).sum()), int((marks[folds == i, :, 0] > -90).sum()))
                for i in [0, 1, 2]
            ],
        )
    np.savez_compressed(dest, **out)


if __name__ == "__main__":
    build(*sys.argv[1:])
