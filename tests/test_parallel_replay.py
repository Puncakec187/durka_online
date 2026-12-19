"""Offline replay of two independent stalls in the same pair of games."""

from unittest import TestCase
from unittest.mock import Mock, patch

from test_recovery_turns import screen

import live_phone
import live_turns as turns
import strategy
import table_view as tv

REMAINING = ["JS", "AC", "7H", "QH", "AH"]
FAN = [
    (18, 738, "6S"),
    (61, 729, "7S"),
    (93, 725, "TS"),
    (144, 718, "KS"),
    (187, 712, "6H"),
    (220, 707, "TH"),
    (269, 704, "JH"),
    (309, 699, "KH"),
    (355, 697, "AH"),
    (389, 693, "TD"),
]
QUEENS = [["QD", None], ["QS", None]]


def lead(*, rejected=False):
    memory = strategy.TableMemory()
    for _ in range(2):
        before = screen(
            ["JS", "9C", "AC", "7H", "QH", "AH"], [], "lead", trump="H", space=73
        )
        memory.observe(before)
    point = turns.turn(before)
    assert point[:2] == tuple(before["centers"]["9C"])
    memory.played(before, point, rejected=rejected)
    return memory


def nine(cover=None, *, seen="9S", hand=REMAINING, **kw):
    return screen(
        hand, [[seen, cover]], "done" if cover else "wait", trump="H", space=73, **kw
    )


def defence(piles=QUEENS, *, fan=FAN, **kw):
    # Feed the exact OCR coordinates and independently verified white strips.
    with patch.object(tv, "_visible_sources", return_value=["7S", "TS", "AH", "TD"]):
        return screen(piles=piles, action="take", fan=fan, trump="C", **kw)


def play(first, fresh):
    phone = object.__new__(live_phone.Port)
    phone.last_move = None
    phone.status = Mock()
    phone.act = Mock()
    phone.read = Mock(return_value=("new", None, fresh))
    for _ in range(2):
        phone.play("old", None, first, {"job": "farm", "started": 123})
    return phone.act


class LeadSuit(TestCase):
    def test_wrong_suit_from_first_wait_until_cover(self):
        memory = lead()
        memory.out.add("9S")
        wait = nine()
        memory.observe(wait)
        self.assertIsNone(turns.turn(wait))
        self.assertFalse(memory.own.confirmed)
        self.assertIn("9S", memory.out)
        first, fresh = nine("JC"), nine("JC", shift=2)
        for state in (first, fresh):
            self.assertTrue(state["uncertain"])
            memory.observe(state)
            self.assertEqual(state["piles"], [["9C", "JC"]])
            self.assertFalse(state["uncertain"])
            self.assertEqual(state["moves"], [{"kind": "add", "cards": ["JS"]}])
        self.assertEqual(memory.own.confirmed, {"9C"})
        self.assertIn("9S", memory.out)
        point = (*fresh["centers"]["JS"], *fresh["throw_target"])
        play(first, fresh).assert_called_once_with("new", point, "farm")

    def test_no_evidence_or_invalidated_lead(self):
        for reason in (
            "no_wait",
            "rejected",
            "epoch",
            "other_rank",
            "other_ink",
            "stock",
            "hand",
            "discard",
            "broken",
        ):
            with self.subTest(reason=reason):
                memory = lead(rejected=reason == "rejected")
                if reason != "no_wait":
                    memory.observe(
                        nine(
                            seen={"other_rank": "8S", "other_ink": "9D"}.get(
                                reason, "9S"
                            )
                        )
                    )
                if reason == "discard":
                    memory.out.add("JC")
                for _ in range(2):
                    state = nine(
                        "JC",
                        hand=REMAINING[::-1] if reason == "hand" else REMAINING,
                        broken=reason == "broken",
                    )
                    if reason == "stock":
                        state["stock_empty"] = True
                    memory.observe(state, epoch=int(reason == "epoch"))
                    self.assertTrue(state["uncertain"])
                    self.assertIsNone(turns.turn(state))

    def test_fresh_change_blocks_throw(self):
        memory = lead()
        memory.observe(nine())
        first, fresh = nine("JC"), nine("QC")
        for state in (first, fresh):
            memory.observe(state)
        self.assertIsNotNone(turns.turn(first))
        play(first, fresh).assert_not_called()

    def test_conflicting_hand_invalidates_unconfirmed_corner(self):
        memory = lead()
        memory.observe(nine())
        memory.observe(nine("JC", hand=REMAINING[::-1]))
        for _ in range(2):
            stale = nine("JC")
            memory.observe(stale)
            self.assertIsNone(turns.turn(stale))

    def test_interleaved_phones_keep_separate_history(self):
        one, two = lead(), strategy.TableMemory()
        one.observe(nine())
        first, fresh = nine("JC"), nine("JC", shift=1)
        reply, repeated = defence(), defence()
        for attack, guard in ((first, reply), (fresh, repeated)):
            two.observe(guard)
            one.observe(attack)
        self.assertEqual(one.own.confirmed, {"9C"})
        self.assertFalse(two.own.confirmed)
        self.assertEqual(
            turns.confirm_throw(first, turns.turn(first), fresh),
            (*fresh["centers"]["JS"], *fresh["throw_target"]),
        )
        self.assertEqual(
            turns.confirm_defence(reply, turns.turn(reply), repeated),
            (*repeated["centers"]["KS"], *repeated["targets"]["QS"]),
        )


class TenIndices(TestCase):
    def test_pickup_then_second_queen_cancels_take_and_allows_king(self):
        memory = strategy.TableMemory()
        hand = ["6S", "7S", "TS", "6H", "TH", "AH", "TD"]
        before = screen(hand, [["JH", "KH"], ["KS", None]], "take", space=60)
        memory.observe(before)
        memory.played(before, tuple(before["button"]))
        self.assertEqual(memory.hand.expected, {c for _, _, c in FAN})
        memory.observe(screen(hand, before["piles"], "wait", space=60))
        after = screen(piles=[], action="wait", fan=FAN)
        memory.observe(after)
        self.assertFalse(after["uncertain"])
        self.assertEqual(memory.hand.order, tuple(c for _, _, c in FAN))
        single, first = defence(QUEENS[:1]), defence()
        fresh = defence(fan=[(x + 2, y, c) for x, y, c in FAN])
        for state in (single, first, fresh):
            memory.observe(state)
            self.assertFalse(state["uncertain"])
        self.assertEqual(turns.turn(single), tuple(single["button"]))
        play(single, first).assert_not_called()
        self.assertEqual(first["centers"]["KS"], [351, 1713])
        self.assertEqual(
            first["moves"], [{"kind": "cover", "target": "QS", "cards": ["KS"]}]
        )
        point = (*fresh["centers"]["KS"], *fresh["targets"]["QS"])
        play(first, fresh).assert_called_once_with("new", point, "farm")

    def test_two_missing_indices_block_a_pending_drag(self):
        first, missing = defence(), defence(fan=FAN[:1] + FAN[3:])
        self.assertTrue(missing["uncertain"])
        self.assertIsNotNone(turns.turn(first))
        play(first, missing).assert_not_called()

    def test_bad_fan_or_unread_board_never_authorizes_take(self):
        for index, replacement in (
            (2, (93, 725, "8S")),
            (3, (161, 718, "KS")),
            (5, (220, 770, "TH")),
            (5, (220, 707, "?H")),
            (7, (309, 699, "JH")),
        ):
            with self.subTest(replacement=replacement):
                fan = FAN.copy()
                fan[index] = replacement
                state = defence(QUEENS[:1], fan=fan)
                self.assertTrue(state["uncertain"])
                self.assertIsNone(turns.turn(state))
        for state in (defence(broken=True), defence(fan=FAN[:3] + FAN[4:])):
            self.assertTrue(state["uncertain"])
            self.assertIsNone(turns.turn(state))
