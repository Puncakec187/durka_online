"""Audit this computer's private batch. Do not copy images, publish or train on guesses."""

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image

import training_frames

from .scan import Vision


def frames(folder):
    for info in sorted(folder.glob("p*-*/*.json")):
        record = json.loads(info.read_text(encoding="utf-8"))
        if record.get("version") != 1 or record.get("image") not in (
            info.stem + ".jpg",
            info.stem + ".png",
        ):
            raise ValueError("Invalid training entry")
        source = (info.parent / record["image"]).read_bytes()
        if hashlib.sha256(source).hexdigest() != record["sha256"]:
            raise ValueError("Frame checksum mismatch")
        with Image.open(io.BytesIO(source), formats=("JPEG", "PNG")) as im:
            if im.size != (record["width"], record["height"]):
                raise ValueError("Unexpected frame size")
            yield info, record, im


def audit(folder):
    vision = Vision()
    seen = set()
    counts = Counter()
    for info, record, image in frames(folder):
        counts["frames"] += 1
        key = (info.parent.name, record["sha256"])
        if key in seen:
            continue
        seen.add(key)
        marks = vision.scan(image)
        hand = [m.card for m in marks if m.zone == "fan"]
        counts["unique"] += 1
        if max(len(hand), len(record["hand"]), len(record["expected"] or [])) >= 11:
            counts["large"] += 1
        if (
            not hand
            or any(m.card == "??" for m in marks)
            or hand != record["hand"]
            or record["uncertain"]
        ):
            counts["review"] += 1
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", nargs="?", type=Path)
    folder = p.parse_args().folder
    if not folder:
        root = training_frames.base()
        cfg = training_frames.settings(root)
        if not cfg:
            raise SystemExit("Нет серии для проверки.")
        folder = root / cfg["folder"]
    print(json.dumps(audit(folder), sort_keys=True))
