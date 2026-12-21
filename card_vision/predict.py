"""Local CPU inference. No device or bot imports."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from .corners import CARDS, corner


def probabilities(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class Reader:
    def __init__(self, path=None):
        if path is None:
            path = Path(__file__).with_name("corner.onnx")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def predict(self, crops, threshold=0.9):
        """One provisional label and a score per crop. Score is uncalibrated."""
        if len(crops) == 0:
            return []
        pixels = np.asarray(crops, dtype=np.uint8)
        if pixels.shape != (len(crops), 2, 72, 32):
            raise ValueError("Expected N x 2 x 72 x 32")
        rank, suit = self.session.run(
            None, {"corners": pixels.astype(np.float32) / 255}
        )
        r, s = probabilities(rank), probabilities(suit)
        labels = r.argmax(1) * 4 + s.argmax(1)
        scores = r.max(1) * s.max(1)
        return [
            (CARDS[i] if score >= threshold and img.any() else "??", float(score))
            for i, score, img in zip(labels, scores, pixels)
        ]

    def compare(self, image, trace):
        """Read a masked snapshot with existing positions. Never mutate the trace."""
        items = [
            (zone, x, y, c)
            for zone in ("fan", "board")
            for x, y, c in trace.get(zone, [])
        ]
        crops = [corner(image, z[1], z[2], z[0]) for z in items]
        return [
            (*item, pred, score)
            for item, (pred, score) in zip(items, self.predict(crops))
        ]
