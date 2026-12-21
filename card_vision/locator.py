"""Neural corner proposals for portrait game regions, independent of table_view."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ZONES = ("board", "fan")


def region(image, zone):
    # Return ink and the transform from region pixels to the game's 486-wide canvas.
    unit = image.width / 486
    hand = zone == "fan"
    factor = 2 if hand else 1
    top = round(image.height * (0.56 if hand else 0.15))
    bottom = round(image.height * (0.99 if hand else 0.65))
    rgb = np.asarray(image.crop((0, top, image.width, bottom)).convert("RGB"))
    r, g, b = cv2.split(rgb)
    black = cv2.inRange(rgb, (0, 0, 0), (147, 147, 147))
    black[cv2.absdiff(r, b) > 32] = 0
    red = cv2.inRange(rgb, (146, 0, 0), (255, 159, 169))
    red[cv2.subtract(r, g) <= 60] = 0
    ink = cv2.resize(
        cv2.bitwise_or(black, red),
        (486 // factor, round((bottom - top) / (unit * factor))),
        interpolation=cv2.INTER_AREA,
    )
    h, w = ink.shape
    ink = np.pad(ink, ((0, -h % 4), (0, -w % 4)))
    return ink, top / unit, factor


class Locator:
    def __init__(self, path=None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path or Path(__file__).with_name("locator.onnx")),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def find(self, image):
        result = {}
        for zone in ZONES:
            ink, offset, scale = region(image, zone)
            heat = self.session.run(
                None, {"ink": ink[None, None].astype(np.float32) / 255}
            )[0][0, 0]
            result[zone] = [
                (x * scale, y * scale + offset, score) for x, y, score in peaks(heat)
            ]
        return result


def peaks(heat, threshold=0.35):
    """Local maxima with sub-cell refinement. Return logical upper-left glyphs."""
    maxima = cv2.dilate(heat, np.ones((5, 3), np.uint8))
    result = []
    for r, c in zip(*np.where((heat == maxima) & (heat > threshold))):
        y0, x0 = max(0, r - 1), max(0, c - 1)
        patch = heat[y0 : r + 2, x0 : c + 2]
        moments = cv2.moments(patch * patch)
        x = 4 * (x0 + moments["m10"] / moments["m00"]) + 1.5 - 6
        y = 4 * (y0 + moments["m01"] / moments["m00"]) + 1.5 - 14
        result.append((float(x), float(y), float(heat[r, c])))
    return sorted(result)
