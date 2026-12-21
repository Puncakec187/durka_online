"""Offline neural card reading. No dependency on table_view or live services."""

import argparse
import json
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .corners import corner
from .locator import Locator
from .v2 import CornerReader


@dataclass(frozen=True)
class Mark:
    zone: str
    x: float
    y: float
    card: str
    location_score: float
    card_score: float


class Vision:
    def __init__(self, locator=None, reader=None):
        self.locator = locator if locator is not None else Locator()
        self.reader = reader if reader is not None else CornerReader()

    def scan(self, image):
        """One portrait game viewport, without PC chrome. Units are 1/486 of width."""
        if not (image.width >= 240 and 1.5 <= image.height / image.width <= 2.4):
            raise ValueError("Expected a portrait game viewport")
        positions = self.locator.find(image)
        landmarks = [
            (zone, x, y, score)
            for zone, group in positions.items()
            for x, y, score in group
        ]
        crops = [corner(image, x, y, zone) for zone, x, y, _ in landmarks]
        preds = self.reader.predict(crops)
        counts = Counter(c for c, _ in preds if c != "??")
        # No information about moves is used to break a tie or to infer a missing card.
        return [
            Mark(zone, x, y, card if counts[card] <= 1 else "??", score, quality)
            for (zone, x, y, score), (card, quality) in zip(landmarks, preds)
        ]


def replay(folder, limit):
    vision = Vision()
    tally = Counter()
    for path in sorted(folder.rglob("*.zip")):
        with zipfile.ZipFile(path) as z:
            if "report.json" not in z.namelist():
                continue
            log = json.loads(z.read("report.json"))
            for frame in log["frames"]:
                if not frame.get("image"):
                    continue
                with z.open(frame["image"]) as src, Image.open(src) as image:
                    marks = vision.scan(image)
                tally["frames"] += 1
                for m in marks:
                    tally[m.zone + ("_unresolved" if m.card == "??" else "_read")] += 1
                if limit and tally["frames"] >= limit:
                    return tally
    return tally


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--limit", type=int, default=20, help="Use 0 for all frames")
    args = p.parse_args()
    print(json.dumps(replay(args.folder, args.limit), sort_keys=True))
