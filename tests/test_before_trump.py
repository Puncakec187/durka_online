"""Verify suit-first recovery in an overlapping hand before spending a trump."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from test_parallel_replay import play
from test_position_recovery import rescan
from test_recovery_turns import FAN, GAPS, defence, screen

import live_turns as turns
import strategy
import table_view as tv


class BeforeTrump(TestCase):
    def test_suit_beats_trump_even_if_another_corner_is_unclear(self):
        memory = strategy.TableMemory()
        frames = []
        for shift in (0, 2):
            raw = defence(shift=shift)
            self.assertEqual(turns.turn(raw)[:2], tuple(raw["centers"]["JC"]))
            first = defence([*GAPS[:9], "KD", "JC"], shift=shift)
            full = defence(FAN, shift=shift + 1)
            g = rescan(raw, first, second=full)
            memory.observe(g)
            self.assertTrue(g["uncertain"])
            self.assertEqual(g["hand"][7], "?D")
            self.assertNotIn("button", g)
            self.assertEqual(g["cover_cards"], ["KD"])
            frames.append(g)
        self.assertFalse(memory.hand.confirmed)
        play(*frames).assert_called_once_with(
            "new", (*frames[1]["centers"]["KD"], *frames[1]["targets"]["TD"]), "farm"
        )

    def test_small_card_with_missing_rank_saves_trump(self):
        hand = ["6S", "TS", "QS", "8H", "KH", "?D", "KD", "AC"]
        # A readable but obscured KD cannot be used as a drag source.
        with patch.object(
            tv, "_visible_sources", return_value=["6S", "TS", "QS", "8H", "KH", "AC"]
        ):
            raw = defence(hand, attack="6D", space=49)
        new = defence([*hand[:5], "7D", "KD", "AC"], attack="6D", space=49)
        recovered = rescan(raw, new)
        self.assertEqual(turns.turn(recovered)[:2], tuple(new["centers"]["7D"]))

    def test_disagreeing_corner_must_not_authorize_an_inferred_drag(self):
        raw = defence()
        full = defence(FAN)
        for change in (
            defence([*FAN[:9], "QD", "JC"]),
            defence(FAN, shift=10),
            defence(FAN, attack="JD"),
            {**full, "trump": "H"},
            {**full, "targets": {"TD": [540, 911]}},
            {**full, "stock_empty": True},
        ):
            self.assertIs(rescan(raw, full, second=change), raw)
        for opts in ({"discarded": {"KD"}}, {"expected": set(FAN) - {"KD"} | {"QD"}}):
            self.assertIs(rescan(raw, full, **opts), raw)
        recovered = rescan(raw, full)
        self.assertIsNone(turns.confirm_defence(recovered, turns.turn(recovered), raw))

    def test_missing_whole_corner_needs_confirmed_hand(self):
        # Preserve the physical gap where the king is hidden.
        raw = screen(
            piles=[["TD", None]],
            action="take",
            fan=[(14 + 33 * i, 721, c) for i, c in enumerate(FAN) if i != 9],
        )
        full = defence(FAN)
        self.assertIs(rescan(raw, full), raw)
        restored = rescan(raw, full, expected=set(FAN))
        self.assertEqual(restored["cover_cards"], ["KD"])
        self.assertNotIn("button", restored)

    def test_no_extra_work_on_visible_natural_cover_or_trump_attack(self):
        for raw in (defence(attack="8D"), defence(attack="8C")):
            with patch.object(tv, "read_table") as scan:
                self.assertIs(tv.recover_frame(object(), raw), raw)
                scan.assert_not_called()

    def test_unresolved_hand_still_plays_verified_trump_after_recheck(self):
        m = strategy.TableMemory()
        raw = defence()
        with patch.object(tv, "read_table", return_value=None):
            frames = [tv.recover_frame(object(), deepcopy(raw)) for _ in range(3)]
        for frame in frames:
            m.observe(frame)
        self.assertIsNone(turns.turn(frames[0]))
        play(*frames[1:]).assert_called_once_with(
            "new", (*raw["centers"]["JC"], *raw["targets"]["TD"]), "farm"
        )
