"""Second corner classifier. Still offline. Keep the original Reader available."""

from pathlib import Path

import numpy as np

from .predict import Reader


class CornerReader(Reader):
    def __init__(self, path=None):
        super().__init__(
            path if path is not None else Path(__file__).with_name("corner_v2.onnx")
        )

    def predict(self, crops, threshold=0.9):
        """Suppress unsupported suit/rank guesses. Use Reader for raw network scores."""
        predictions = super().predict(crops, threshold)
        if not predictions:
            return []
        pixels = np.asarray(crops, dtype=np.uint8)
        # Both glyphs must be visible in the expected ink colour. Avoid the next corner.
        rank = pixels[:, :, 10:37, 4:19].sum((2, 3))
        suit = pixels[:, :, 49:61, 3:20].sum((2, 3))
        visible = np.minimum(rank, suit) >= 32 * 255
        return [
            (card, score) if card == "??" or ok[int(card[1] in "DH")] else ("??", 0.0)
            for (card, score), ok in zip(predictions, visible)
        ]
