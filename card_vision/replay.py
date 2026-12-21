"""Shadow comparison on saved masked diagnostics only."""

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import table_snapshot
import table_view

from .corners import CARDS
from .predict import Reader


def replay(folder, limit):
    reader = Reader()
    counts = Counter()
    for path in sorted(Path(folder).rglob("*.zip")):
        with zipfile.ZipFile(path) as z:
            if "report.json" not in z.namelist():
                continue
            log = json.loads(z.read("report.json"))
            for frame in log["frames"]:
                if not frame.get("image"):
                    continue
                with table_snapshot.decode(z.read(frame["image"])) as im:
                    trace = {}
                    table_view.read_table(im, trace=trace)
                    for zone, x, y, old, new, score in reader.compare(im, trace):
                        status = (
                            "abstain"
                            if new == "??"
                            else "new_candidate"
                            if old not in CARDS
                            else "agree"
                            if old == new
                            else "disagree"
                        )
                        counts[zone + "_" + status] += 1
                    counts["frames"] += 1
                if limit and counts["frames"] >= limit:
                    return counts
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(replay(args.folder, args.limit), sort_keys=True))
