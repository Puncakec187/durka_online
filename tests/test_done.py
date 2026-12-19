"""Replay the four covered piles with KH and 8C left, without a phone."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import farm_once
import live_phone
import live_turns as turns
import table_view as tv

PAIRS = [["6S", "AS"], ["6H", "AH"], ["6D", "9D"], ["9S", "9C"]]
DONE = (204, 2104)


def screen(*, hand=("KH", "8C"), short=False, nav=False, joined=False, trump="C"):
    # Supply card codes and trump. Detect actual piles, separate card
    # faces in the hand, toolbar and action from pixels.
    h = 864 if short else 999
    f = np.full((h, 486, 3), (80, 114, 148), np.uint8)
    foot = h - 100
    f[foot:] = 232
    for x in (318, 393, 455):
        f[foot + 14 : foot + 60, x : x + 12] = (240, 52, 52)
    for x in (47, 72, 97, 122):
        f[foot + 31 : foot + 59, x : x + 17] = (240, 52, 52)
    top = foot - (170 if short else 212)
    f[top:foot, 61:251] = f[top:foot, 257:451] = 255
    if joined:  # a missing middle index must not look like a wide pair
        f[top:foot, 145:345] = 255
    fan = [(77, top + 28, hand[0]), (280, top + 15, hand[1])]
    marks = []
    for (x, y), (a, b) in zip(((56, 184), (208, 184), (350, 184), (208, 365)), PAIRS):
        f[y : y + 145, x : x + 84] = 255
        f[y + 14 : y + 159, x + 31 : x + 115] = 255
        marks.extend(((x + 10, y + 8, a), (x + 41, y + 22, b)))
    if nav:
        f = np.pad(f, ((0, 54), (0, 0), (0, 0)), constant_values=24)
    im = Image.fromarray(f)
    if not short:
        im = im.resize((1080, 2220))
    with (
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=sorted(marks)),
        patch.object(tv, "_trump_and_stock", return_value=(trump, False)),
    ):
        return tv.read_table(im)


class DoneTests(TestCase):
    def test_four_pairs_end_attack_after_confirmation_only_once(self):
        g = screen()
        self.assertEqual(g["piles"], PAIRS)
        self.assertEqual(g["action"], "done")
        self.assertFalse(g["uncertain"])
        self.assertEqual(turns.turn(g), DONE)
        self.assertEqual(farm_once.move(g, None, scan=(True, "done", None)), DONE)
        phone = object.__new__(live_phone.Port)
        phone.last_move = None
        phone.act, phone.status = Mock(), Mock()
        phone.read = Mock(
            side_effect=[
                ("changed", None, screen(hand=("AD", "8C"))),
                ("confirmed", None, screen()),
            ]
        )
        job = {"started": 123, "job": "farm"}
        phone.play("a", None, g, job)
        phone.act.assert_not_called()
        phone.play("b", None, g, job)
        phone.play("c", None, g, job)
        phone.act.assert_called_once_with("confirmed", DONE, "farm")

    def test_short_portrait_excludes_hand_and_navigation_from_table(self):
        for nav in (False, True):
            g = screen(short=True, nav=nav)
            self.assertEqual(g["piles"], PAIRS)
            self.assertEqual(turns.turn(g), (92, 812))

    def test_wide_pair_does_not_skip_an_available_throw(self):
        # Aces appear only on the covering cards.
        g = screen(hand=("AD", "8C"))
        self.assertEqual(g["moves"], [{"kind": "add", "cards": ["AD"]}])
        self.assertEqual(turns.turn(g)[:2], tuple(g["centers"]["AD"]))
        self.assertEqual(len(turns.turn(g)), 4)

    def test_unverified_pair_or_trump_cannot_finish(self):
        for kw in ({"joined": True}, {"hand": ("?H", "8C")}, {"trump": "?"}):
            with self.subTest(**kw):
                g = screen(**kw)
                self.assertTrue(g["uncertain"])
                self.assertIsNone(turns.turn(g))
                self.assertIsNone(turns.confirm_throw(screen(), DONE, g))

    def test_one_clear_club_and_split_outlines_need_another_reading(self):
        f = np.zeros((999, 486, 3), np.uint8)
        masks = tv._masks(f)
        first = [("?", None), ("C", False), ("?", False), ("?", False)]
        for last in (("C", False), ("?", False), ("S", False), ("C", True)):
            with (
                self.subTest(last=last),
                patch.object(
                    tv, "_read_trump", side_effect=[*first, ("?", False), last]
                ),
            ):
                expected = ("C", False) if last == ("C", False) else ("?", None)
                self.assertEqual(tv._trump_and_stock(f, masks), expected)
