from unittest import TestCase
from unittest.mock import patch

import live_phone as lp
import live_turns as turns


class Retry(TestCase):
    def setUp(self):
        self.raw = {
            "phase": "table",
            "action": "take",
            "trump": "S",
            "stock_empty": True,
            "hand": ["8H"],
            "piles": [["AS", "6S"], ["AD", None]],
            "issue": "board",
            "moves": [],
            "uncertain": True,
        }
        self.clean = dict(
            self.raw,
            uncertain=False,
            piles=[["AC", "6S"], ["AD", None]],
            button=[204, 2104],
            centers={"8H": [500, 1780]},
            targets={"AD": [720, 880]},
        )
        self.context = {
            "stalled": True,
            "expected": {"8H"},
            "trump": "S",
            "discarded": {"AS"},
        }

    def test_only_covered_pair_can_change(self):
        with patch.object(lp.table_view, "read_table", return_value=self.clean):
            r = lp.stalled_turn(object(), self.raw, self.context)
            self.assertEqual(turns.turn(r), (204, 2104))
            self.assertTrue(self.raw["uncertain"])
            self.assertIsNone(turns.confirm_defence(r, turns.turn(r), self.raw))
            self.clean["piles"][-1][0] = "AH"
            self.assertIs(lp.stalled_turn(object(), self.raw, self.context), self.raw)

    def test_no_retry_during_transition_or_unknown_hand(self):
        with patch.object(lp.table_view, "read_table", return_value=self.clean):
            for changes in (
                {"stalled": False},
                {"expected": None},
                {"trump": "H"},
                {"discarded": {"AC"}},
            ):
                self.assertIs(
                    lp.stalled_turn(object(), self.raw, {**self.context, **changes}),
                    self.raw,
                )

    def test_done_requires_visible_button_and_legal_pairs(self):
        raw = dict(
            self.raw,
            action="done",
            hand=["8H", "??"],
            issue="hand",
            piles=[["6D", "7D"]],
        )
        with patch.object(lp.table_view, "read_table", return_value=None):
            self.assertIs(lp.stalled_turn(object(), raw, self.context), raw)
            raw["fan_check"] = {"button": [204, 2104]}
            self.assertEqual(
                turns.turn(lp.stalled_turn(object(), raw, self.context)), (204, 2104)
            )
            raw["piles"] = [["7D", "6D"]]
            self.assertIs(lp.stalled_turn(object(), raw, self.context), raw)
