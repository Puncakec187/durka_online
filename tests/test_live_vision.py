from unittest import TestCase
from unittest.mock import patch

from test_frame_recovery import photo

import table_view
from card_vision import runtime


class LiveVision(TestCase):
    def test_complete_frame(self):
        zones = {
            "fan": [(24, 715, "7S"), (160, 715, "7D"), (297, 715, "7H")],
            "board": [(212, 308, "AH")],
        }
        with (
            patch.object(runtime, "scan", return_value=zones),
            patch.object(runtime, "read_trump", return_value=("D", True)),
            patch.object(table_view, "_read_hand", side_effect=AssertionError),
            patch.object(table_view, "_read_board", side_effect=AssertionError),
        ):
            state = table_view.read_live_table(photo(tone=240))
        self.assertEqual(state["hand"], ["7S", "7D", "7H"])
        self.assertEqual(state["piles"], [["AH", None]])
        self.assertIn("7D", state["centers"])

    def test_fourteen(self):
        xs = [17, 46, 69, 105, 135, 166, 196, 226, 255, 284, 315, 344, 376, 397]
        cards = [
            "8S",
            "9S",
            "TS",
            "JS",
            "QS",
            "AS",
            "7C",
            "9C",
            "AC",
            "7H",
            "9H",
            "8D",
            "9D",
            "QD",
        ]
        hand = [(x, 737 - round(i * 43 / 13), cards[i]) for i, x in enumerate(xs)]
        points = runtime.fan_targets(hand, 899)
        self.assertEqual(len(points), 14)
        self.assertLess(points[hand[-2][:2]], 382)
        self.assertFalse(runtime.fan_targets(hand[:5] + hand[6:], 899))

    def test_failure_is_temporary(self):
        def missing():
            raise ImportError

        session = runtime.Session(missing)
        with self.assertLogs("card_vision.runtime"):
            self.assertIsNone(session.run(lambda m: m))
        self.assertGreater(session.retry_at, 0)
