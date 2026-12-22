"""Private images are not required for the dense-hand regression tests."""
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from card_vision import runtime
from card_vision.v3 import FullVision, _narrow_votes


class DenseV4(TestCase):
    def test_select_models(self):
        for name, version in (("v4", "v4"), ("v3", "v3"), ("", "v4")):
            with patch.dict(os.environ, TREFA_VISION=name):
                self.assertEqual(runtime._load().version, version)
        with self.assertRaises(ValueError):
            FullVision(version="unknown")

    def test_default_and_classic(self):
        with patch.dict(os.environ):
            os.environ.pop("TREFA_VISION", None)
            self.assertEqual(runtime.Session(runtime._load).run(lambda m: m.version), "v4")
            os.environ["TREFA_VISION"] = "classic"
            self.assertIsNone(runtime.Session(runtime._load).run(lambda m: m.version))

    def test_valid_tall_fan_only(self):
        xs = [18, 47, 94, 133, 170, 209, 245, 285, 321, 353, 400]
        ys = [778, 771, 763, 757, 752, 748, 743, 740, 736, 734, 731]
        hand = list(zip(xs, ys, "6S TS JS 9H AH 7D JD AD 9C TC AC".split()))
        with patch.dict(os.environ, TREFA_VISION="v3"):
            self.assertFalse(runtime.fan_targets(hand, 953))
        with patch.dict(os.environ):
            os.environ.pop("TREFA_VISION", None)
            points = runtime.fan_targets(hand, 953)
            self.assertEqual(len(points), 11)
            self.assertEqual(points, runtime.fan_targets(hand, 938))
            self.assertFalse(runtime.fan_targets(hand, 899))
            self.assertFalse(runtime.fan_targets(hand[:-1] + [(400, 724, "AC")], 953))
            self.assertFalse(runtime.fan_targets(hand[:4]+hand[5:], 953))
            self.assertFalse(runtime.fan_targets(hand[:-1]+[(400, 731, "??")], 953))

    def test_partial_needs_ink_agreement_and_quality(self):
        ink = np.zeros((2, 72, 32), np.uint8)
        ink[0, 5:9, 8:13] = 255
        ink[0, 22:36, 11:13] = 255
        ink[0, 50:61, 8:14] = 255

        def votes(cards, tile=ink, confidence=.99):
            answers = [(c, confidence) for c in cards]
            with patch("card_vision.v3.Reader.predict", return_value=answers):
                return _narrow_votes(None, [tile] * len(answers))

        self.assertTrue(votes(["7S"] * 5))
        self.assertFalse(votes(["7S"] * 4))
        self.assertFalse(votes(["7S"] * 6 + ["8S"]))
        self.assertFalse(votes(["7S"] * 8, confidence=.91))
        self.assertFalse(votes(["7D"] * 8))
        for a,b in [(0, 14), (22, 46), (48, 62)]:
            hidden = ink.copy()
            hidden[:, a:b] = 0
            self.assertFalse(votes(["7S"] * 8, hidden))
