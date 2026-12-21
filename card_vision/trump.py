"""Neural suit and stock reader for V3's normalized 486x999 BGR frames."""

from pathlib import Path

import cv2 as cv
import numpy as np


def indicator(frame):
    """Reject missing / moving deck before feeding the two ink channels."""
    if frame.shape != (999, 486, 3) or frame.dtype != np.uint8:
        return None
    patch = frame[324:424, :76]
    white = cv.inRange(patch, (201, 201, 201), (255, 255, 255))
    face = cv.countNonZero(white[56:95, 36:58])
    if face < 40 and cv.countNonZero(white[14:100, 4:36]) < 40:
        empty = True
        area = patch[14:98, 4:76]
        limits = (1300, 2650)
    elif 230 <= face <= 660:
        empty = False
        area = patch[56:88, 7:39]
        limits = (75, 345)
    else:
        return None

    b, g, r = cv.split(area)
    red = cv.inRange(area, (0, 0, 166), (169, 153, 255))
    red[cv.subtract(r, g) <= 66] = 0
    black = cv.inRange(area, (0, 0, 0), (120, 120, 120))
    black[(cv.subtract(b, r) >= 34) | (cv.subtract(g, r) >= 30)] = 0
    channels = [black, red]
    return np.stack(
        [cv.resize(m, (32, 32), interpolation=cv.INTER_AREA) for m in channels]
    ), empty, [cv.countNonZero(m) for m in channels], limits


class TrumpReader:
    def __init__(self, path=None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path or Path(__file__).with_name("trump_v3.onnx")),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def read(self, frame):
        sample = indicator(frame)
        if sample is None:
            return "?", None
        ink, empty, amount, (low, high) = sample
        logits = self.session.run(None, {"ink": ink[None].astype(np.float32) / 255})[0][0]
        if not np.isfinite(logits).all():
            return "?", None
        label = int(np.argmax(logits))
        score = 1.0 / np.exp(logits - logits[label]).sum()
        suit = "CDHS"[label % 4]
        if (
            score < 0.98
            or empty != (label >= 4)
            or not low <= amount[int(suit in "DH")] <= high
        ):
            return "?", None
        return suit, empty
