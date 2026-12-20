"""Replay game 79 without device access. Only the rightmost card was visible."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from test_parallel_replay import play
from test_recovery_turns import screen

import live_turns as turns
import strategy
import table_view as tv


def clipped(card="QH", *, cover="7H", x=393, **kw):
    return screen(piles=[["8S", cover]], trump="H", fan=[(x, 695, card)], **kw)


def scan(raw, first, second, **kw):
    with patch.object(tv, "read_table", side_effect=[first, second]):
        return tv.recover_frame(object(), raw, **kw)


class CroppedDone(TestCase):
    def test_game_79_three_scans_and_two_frames_allow_a_single_tap(self):
        memory = strategy.TableMemory()
        frames = []
        for _ in range(2):
            raw = clipped()
            self.assertIsNone(turns.turn(raw))
            self.assertEqual(raw["issue"], "spacing")
            state = scan(raw, clipped(x=392), clipped(x=392))
            memory.observe(state)
            self.assertTrue(state["uncertain"])
            self.assertEqual(turns.turn(state), (204, 2104))
            for name in ("centers", "button", "throw_target"):
                self.assertNotIn(name, state)
            self.assertFalse(memory.hand.order)
            frames.append(state)
        frames[1]["done_only"] = [205, 2104]
        play(*frames).assert_called_once_with("new", (205, 2104), "farm")

    def test_conflicts_and_visible_throws_block_the_fallback(self):
        raw = clipped()
        for kw in (
            {"trump": "C"},
            {"discarded": {"8S"}},
            {"expected": {"QH", "7C"}},
            {"expected": {"8H", "TS"}},
        ):
            self.assertIs(scan(raw, raw, raw, **kw), raw)
        for other in (clipped("KH"), clipped(cover="9H"), None):
            self.assertIs(scan(raw, raw, other), raw)
        for state in (
            clipped("8C"),
            clipped("7S"),
            clipped("?H"),
            clipped(cover=None),
            clipped(cover="7C"),
            clipped(broken=True),
            clipped(action="pass"),
        ):
            self.assertNotIn("done_check", state)
            self.assertIsNone(turns.turn(scan(state, state, state)))

    def test_changed_table_or_newly_visible_cards_cancel_the_tap(self):
        raw = clipped()
        first = scan(raw, raw, raw)
        for other in (
            raw,
            {**first, "done_only": [205, 2000]},
            {**first, "piles": [["8S", "7D"]]},
            {**first, "stock_empty": True},
            {**first, "action": "wait"},
            {**first, "hand": ["KH"]},
            screen(["8C", "9S", "QH"], [["8S", "7H"]], trump="H", space=149),
        ):
            self.assertIsNone(
                turns.confirm_throw(first, turns.turn(first), deepcopy(other))
            )
