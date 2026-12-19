"""Replay the KC/7S overlap from the 250-credit game, without a phone."""

from unittest import TestCase
from unittest.mock import Mock

from test_recovery_turns import screen

import live_phone
import live_turns as turns
import strategy

HAND = ["TC", "7D", "9D", "KD", "8S"]


def dealt(hand=HAND, card="KC", trump="S", reads=2):
    memory = strategy.TableMemory()
    before = [hand[0], card, *hand[1:]]
    for _ in range(2):
        state = screen(before, [], "lead", trump=trump, space=73)
        memory.observe(state)
    memory.played(state, (*state["centers"][card], 540, 960))
    for _ in range(reads):
        memory.observe(screen(hand, [[card, None]], "wait", trump=trump, space=73))
    return memory


def overlap(hand=HAND, attack="KS", cover="7S", trump="S", action="done", **kw):
    return screen(hand, [[attack, cover]], action, trump=trump, space=73, **kw)


class OwnOverlap(TestCase):
    def test_from_logged_observations_to_one_verified_drag(self):
        memory = dealt()
        self.assertIn("KC", memory.own.confirmed)
        first, fresh = overlap(), overlap(shift=2)
        for state in (first, fresh):
            self.assertTrue(state["uncertain"])
            self.assertNotIn("button", state)
            self.assertNotIn("centers", state)
            self.assertIsNone(turns.turn(state))
            memory.observe(state)
            self.assertFalse(state["uncertain"])
            self.assertEqual(state["piles"], [["KC", "7S"]])
            self.assertEqual(state["own_card"], "KC")
            self.assertEqual(state["moves"][0]["cards"], ["7D", "KD"])
        port = object.__new__(live_phone.Port)
        port.last_move = None
        port.status = Mock()
        port.act = Mock()
        port.read = Mock(return_value=("second", None, fresh))
        for _ in range(2):
            port.play("first", None, first, {"job": "farm", "started": 123})
        point = (*fresh["centers"]["7D"], *fresh["throw_target"])
        self.assertNotEqual(first["centers"]["7D"], fresh["centers"]["7D"])
        port.act.assert_called_once_with("second", point, "farm")

    def test_changed_fresh_frame_blocks_throw(self):
        memory = dealt()
        state, fresh = overlap(), overlap(cover="8C", attack="7C")
        for frame in (state, fresh):
            memory.observe(frame)
        self.assertIsNotNone(turns.turn(state))
        self.assertIsNone(turns.confirm_throw(state, turns.turn(state), fresh))

    def test_no_throw_when_ranks_do_not_match(self):
        hand = ["TC", "6D", "9D", "QD", "8S"]
        memory = dealt(hand, "KH", "D")
        state, fresh = [overlap(hand, "KD", "7D", "D") for _ in range(2)]
        for frame in (state, fresh):
            memory.observe(frame)
            self.assertEqual(frame["piles"], [["KH", "7D"]])
        self.assertEqual(
            turns.confirm_throw(state, turns.turn(state), fresh), tuple(fresh["button"])
        )

    def test_no_proof_or_memory_reset(self):
        for reads, epoch in ((0, 0), (1, 0), (2, 1)):
            memory = dealt(reads=reads)
            state = overlap()
            memory.observe(state, epoch=epoch)
            self.assertTrue(state["uncertain"])
            self.assertIsNone(turns.turn(state))

    def test_unreliable_frames_and_different_cards_stay_blocked(self):
        memory = dealt()
        for state in (
            overlap(broken=True),
            overlap(attack="QS"),
            overlap(attack="KH", cover="7H", trump="H"),
            overlap(hand=["TC", "9D", "KD", "8S"]),
            overlap(hand=["TC", "7D", "9D", "KC", "8S"]),
            overlap(hand=["TC", "7D", "9D", "7S", "8S"]),
            overlap(hand=["TC", "7D", "?D", "KD", "8S"]),
            overlap(action="unknown"),
        ):
            memory.observe(state)
            self.assertNotIn("own_card", state)
            self.assertIsNone(turns.turn(state))

    def test_discarded_cards_cannot_reappear(self):
        for card in ("KC", "7S"):
            memory = dealt()
            memory.out.add(card)
            state = overlap()
            memory.observe(state)
            self.assertTrue(state["uncertain"])
            self.assertIsNone(turns.turn(state))

    def test_followup_drag_does_not_forget_existing_pair(self):
        memory = dealt()
        state = overlap()
        memory.observe(state)
        memory.played(state, turns.turn(state))
        remaining = [c for c in HAND if c != "7D"]
        for _ in range(2):
            fresh = screen(remaining, [["KS", "7S"], ["7D", None]], "pass", trump="S")
            memory.observe(fresh)
            self.assertEqual(fresh["piles"], [["KC", "7S"], ["7D", None]])
        self.assertEqual(memory.own.confirmed, {"KC", "7D"})
