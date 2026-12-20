"""Replay a partially hidden ten after a pickup. No device or account."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from test_parallel_replay import play
from test_position_recovery import rescan
from test_recovery_turns import screen

import live_turns as turns
import table_view as tv


def scans(shift=0):
    cards = ["6C", "7C", "6H", "7H", "TH", "KH", "6D", "7D", "8D", "9D"]

    def frame(codes, xs, visible):
        fan = [(x + shift, 738 - i * 5, c) for i, (x, c) in enumerate(zip(xs, codes))]
        with patch.object(tv, "_visible_sources", return_value=visible):
            return screen(piles=[["8H", None]], action="take", trump="S", fan=fan)

    raw = cards.copy()
    raw[4], raw[7] = "?H", "?D"
    return (
        frame(
            raw, [18, 61, 102, 145, 177, 227, 271, 313, 351, 392], ["7C", "7H", "9D"]
        ),
        frame(
            cards[:7] + cards[8:],
            [18, 61, 102, 145, 177, 228, 270, 352, 393],
            ["7C", "7H", "TH", "9D"],
        ),
        frame(
            cards,
            [18, 61, 102, 145, 177, 228, 270, 313, 351, 393],
            ["7C", "7H", "TH", "7D", "9D"],
        ),
    )


class SharedCover(TestCase):
    def test_game82_drag_only_even_if_one_read_drops_another_corner(self):
        raw, short, full = scans()
        self.assertIsNone(turns.turn(raw))
        self.assertTrue(short["cover_only"])
        self.assertFalse(full["uncertain"])
        first = rescan(raw, short, second=full, expected=set(full["hand"]))
        raw2, short2, full2 = scans(2)
        fresh = rescan(raw2, full2, second=short2)
        for g in (first, fresh):
            self.assertTrue(g["uncertain"])
            self.assertEqual(g["cover_cards"], ["TH"])
            self.assertNotIn("button", g)
            self.assertNotIn("7D", g["hand"])
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"]["TH"], *fresh["targets"]["8H"]), "farm"
        )

    def test_disagreeing_card_target_or_location_keeps_turn_blocked(self):
        raw, short, full = scans()
        shifted = deepcopy(full)
        shifted["centers"]["TH"][0] += 40
        for other in (
            shifted,
            short,
            {**full, "trump": "C"},
            {**full, "piles": [["9H", None]]},
            {**full, "targets": {"8H": [1, 2]}},
            {**full, "hand": full["hand"][::-1]},
        ):
            self.assertIs(rescan(raw, short, second=other), raw)
        self.assertIs(rescan(raw, short, second=full, discarded={"TH"}), raw)
        self.assertIs(rescan(raw, short, second=full, discarded={"8H"}), raw)
