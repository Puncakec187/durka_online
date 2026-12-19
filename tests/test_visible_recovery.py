"""Game 55/56 regression tests with synthetic outlines; no VSPhone requests."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_parallel_replay import play
from test_recovery_turns import canvas, screen

import live_turns as turns
import strategy
import table_view as tv

HAND = ["7S", "JS", "KS", "TC", "JD", "JD", "KD", "6H", "KH", "AH"]
PAIRS = [["KC", "AC"], ["KD", "AD"], ["AS", "AH"]]


def defend(hand=HAND, attack="6S", **kw):
    return screen(hand, [[attack, None]], "take", trump="H", space=43, **kw)


def done(
    *,
    extra=(317, 342, "??"),
    hand=("9D", "9H", "QH"),
    shift=0,
    broken=False,
    pairs=PAIRS,
    action="done",
):
    a = canvas()
    marks = []
    for i, (x, (attack, cover)) in enumerate(zip([54, 194, 327], pairs)):
        a[300:451, x : x + 87] = 255
        a[316:467, x + 31 : x + 118] = 255
        marks.extend(
            [(x + 10, 308, attack), (x + 40, 324 + (shift if i == 0 else 0), cover)]
        )
    if broken:
        a[490:625, 175:260] = 255
    if extra:
        marks.append(extra)
    fan = [(24 + i * 151, 730 - i * 10, c) for i, c in enumerate(hand)]
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=("H", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=sorted(marks)),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class DuplicateHand(TestCase):
    def test_game_55_uses_seven_not_the_duplicates(self):
        m = strategy.TableMemory()
        a, b = defend(), defend(shift=2)
        for g in (a, b):
            m.observe(g)
            self.assertTrue(g["uncertain"])
            self.assertEqual(g["duplicate_hand"], "JD")
            self.assertNotIn("JD", g["centers"])
            self.assertNotIn("JD", g["cover_cards"])
            self.assertNotIn("button", g)
            self.assertFalse(m.hand.confirmed)
        play(a, b).assert_called_once_with(
            "new", (*b["centers"]["7S"], *b["targets"]["6S"]), "farm"
        )

    def test_no_blind_take_transfer_or_trump(self):
        for g in (
            defend(attack="AS"),
            defend(attack="JD"),
            defend(broken=True),
            defend(HAND[:-1] + ["KH"]),
            defend(HAND[:-1] + ["??"]),
            defend(["JD", "JD", *HAND[-3:]], "TD"),
        ):
            self.assertIsNone(turns.turn(g))
            self.assertNotIn("button", g)

    def test_position_change_or_shift_cancels(self):
        a = defend()
        for b in (defend(attack="8S"), defend(HAND[:-1] + ["QH"]), defend(shift=9)):
            self.assertIsNone(turns.confirm_defence(a, turns.turn(a), b))

    def test_duplicate_can_be_any_rank(self):
        for rank in "6789TJQKA":
            g = defend(
                ["7S", rank + "D", rank + "D", "9C", "QC", "KC", "AC", "6H", "TH", "AH"]
            )
            self.assertEqual(turns.turn(g)[:2], tuple(g["centers"]["7S"]))


class DoneGeometry(TestCase):
    def test_game_56_needs_consistent_done(self):
        for first in (done(), done(extra=None, shift=19)):
            self.assertTrue(first["rechecked_done"])
            self.assertEqual(first["piles"], PAIRS)
            second = done(extra=None)
            play(first, second).assert_called_once_with(
                "new", tuple(second["button"]), "farm"
            )
            play(first, done(action="wait")).assert_not_called()

    def test_no_removal_of_legible_or_physical_extra_card(self):
        for g in (
            done(extra=(317, 342, "8D")),
            done(extra=(317, 342, "?D")),
            done(extra=(135, 350, "??")),
            done(broken=True),
            done(extra=None, shift=30),
            done(pairs=[["KC", "QC"], *PAIRS[1:]]),
            done(hand=("9D", "9H", "KH")),
        ):
            self.assertIsNone(turns.turn(g))
            self.assertNotIn("rechecked_done", g)

    def test_match_in_hand_not_skipped(self):
        g = done(hand=("9D", "9H", "KH"), extra=None)
        self.assertIn("KH", g["moves"][0]["cards"])
        play(done(), g).assert_not_called()
