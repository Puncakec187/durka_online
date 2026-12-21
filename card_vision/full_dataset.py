"""Local preprocessing for the full-frame hand reader. Never export raw images."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .corners import CARDS, corner
from .locator import region


def read_image(folder, rec):
    info = (folder / rec["file"]).resolve()
    if not info.is_relative_to(folder.resolve()):
        raise ValueError("Unexpected path")
    meta = json.loads(info.read_text(encoding="utf-8"))
    if meta["image"] not in (info.stem + ".jpg", info.stem + ".png"):
        raise ValueError("Unexpected filename")
    data = (info.parent / meta["image"]).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if not sha.startswith(rec["key"]) or sha != meta["sha256"]:
        raise ValueError("Source mismatch")
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as im:
        if im.size != (meta["width"], meta["height"]):
            raise ValueError("Size mismatch")
        return im.convert("RGB")


def manifest(path):
    rows = json.loads(path.read_text(encoding="utf8"))
    for field in ("game", "signature", "key"):
        splits = {}
        for row in rows:
            if (
                row["fold"] not in (0, 1, 2)
                or splits.setdefault(row[field], row["fold"]) != row["fold"]
            ):
                raise ValueError(f"Cross-fold {field}")
    return sorted(rows, key=lambda r: r["fold"])


def prepare(folder, index, out):
    cv2.setNumThreads(1)
    records = manifest(index)

    def extract(r):
        labels = r["hand"]
        if (
            not labels
            or len(set(labels)) != len(labels)
            or not set(labels) <= set(CARDS)
        ):
            raise ValueError("Invalid hand")
        with read_image(folder, r) as im:
            ink, top, s = region(im, "fan")
            if ink.shape[0] > 240:
                raise ValueError("Unsupported height")
            full = np.pad(ink, ((0, 240 - len(ink)), (0, 0)))
            coords = np.full((24, 2), -100.0, np.float32)
            cards = []
            if len(r["marks"]) != len(labels):
                if r["fold"] != 0:
                    raise ValueError("Missing training landmarks")
            else:
                for i, ((x, y), c) in enumerate(zip(r["marks"], labels)):
                    coords[i] = (x / s, (y - top) / s)
                    tile = corner(im, x, y, "fan")
                    cards.append(
                        (
                            hashlib.sha256(tile.tobytes()).digest(),
                            tile,
                            CARDS.index(c),
                            i,
                        )
                    )
            return full, coords, cards

    seen = set()
    region_seen = set()
    samples = []
    hands = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r, (ink, xy, cards) in zip(records, pool.map(extract, records)):
            for k, tile, y, i in cards:
                if k in seen:
                    continue
                seen.add(k)
                if r["fold"] != 0:
                    samples.append((tile, y, r["fold"], len(cards), i, r["game"]))
            digest = hashlib.sha256(ink.tobytes()).digest()
            if digest not in region_seen and r["fold"] != 0:
                hands.append((ink, xy, r["fold"], len(cards), r["game"]))
            region_seen.add(digest)
    arrays = dict(
        zip(("X", "y", "fold", "n", "i", "game"), map(np.asarray, zip(*samples)))
    )
    arrays.update(
        zip(
            ("ink", "xy", "region_fold", "region_size", "region_game"),
            map(np.asarray, zip(*hands)),
        )
    )
    for f in (2, 1):
        ids = arrays["fold"] == f
        if len(set(arrays["y"][ids])) != len(CARDS):
            raise ValueError("Not all classes represented")
        print(
            "fold",
            f,
            "corners",
            ids.sum(),
            "dense",
            (ids & (arrays["n"] >= 10)).sum(),
            "fans",
            (arrays["region_fold"] == f).sum(),
        )
    np.savez(out, **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("index", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.folder, a.index, a.out)
