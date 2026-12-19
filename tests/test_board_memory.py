"""Cross-frame board recovery for both seats. No network or live wagers."""

from copy import deepcopy
from unittest import TestCase

from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import screen

import cards
import live_turns as turns
import strategy

BEFORE = ["AS", "7C", "9D", "JD", "9H"]
AFTER = ["AS", "7C", "JD", "9H"]
PAIR = [["9C", "JC"]]
HIDDEN = [["9C", "?C"], ["9D", "QD"]]


def frame(piles=HIDDEN, hand=AFTER, action="done", **kw):
    return screen(
        hand, piles, action, trump="H", space=85 if len(hand) == 5 else 105, **kw
    )


def remember(state, count=2):
    m = strategy.TableMemory()
    for _ in range(count):
        m.observe(deepcopy(state))
    return m


def threw(rejected=False):
    first = frame(PAIR, BEFORE)
    m = remember(first)
    m.played(first, turns.turn(first), rejected=rejected)
    return m


class BoardHistory(TestCase):
    def test_learn_clear_pair_with_unrelated_partial_card(self):
        g = frame([["9C", "JC"], ["9D", "?D"]])
        m = remember(g)
        self.assertEqual(m.own.board.confirmed, {"9C", "JC", "9D"})
        fresh = frame()
        m.observe(fresh)
        self.assertEqual(fresh["restored_table"], ["JC"])
        self.assertNotIn("QD", m.own.board.confirmed)
        missing = frame([["9C", "?C"], ["9D", None]], action="pass")
        remember(g).observe(missing)
        self.assertNotIn("restored_table", missing)

    def test_empty_wait_with_unread_trump_clears_previous_pairs(self):
        m = remember(frame(PAIR))
        m.observe({"phase": "table", "action": "wait", "trump": "?", "piles": []})
        g = frame([["9C", "?C"]])
        m.observe(g)
        self.assertIsNone(turns.turn(g))

    def test_game_48_answer_is_visible_before_throw(self):
        m = threw()
        # The animation at 97.34 s has one bad pile. It cannot confirm anything.
        m.observe(frame([["9C", "?C"], ["QD", "??"]], action="wait"))
        states = [frame(), frame(shift=2)]
        for g in states:
            self.assertIsNone(turns.turn(g))
            m.observe(g)
            self.assertEqual(g["restored_table"], ["JC"])
            self.assertEqual(g["piles"], [["9C", "JC"], ["9D", "QD"]])
            self.assertIn("JD", g["moves"][0]["cards"])
        fresh = states[-1]
        point = (*fresh["centers"]["JD"], *fresh["throw_target"])
        play(*states).assert_called_once_with("new", point, "farm")
        self.assertIn("9D", m.own.confirmed)

    def test_order_and_multiple_partial_covers(self):
        m = remember(frame([["9C", "JC"], ["9D", "QD"]]))
        g = frame([["9D", "?D"], ["9C", "?C"]])
        m.observe(g)
        self.assertEqual(g["restored_table"], ["QD", "JC"])
        self.assertEqual(g["piles"], [["9D", "QD"], ["9C", "JC"]])

    def test_no_matching_rank_ends_attack(self):
        hand = ["AS", "7C", "KD", "6H"]
        for action in ("done", "pass"):
            m = remember(frame(PAIR, hand))
            states = [frame([["9C", "?C"]], hand, action) for _ in range(2)]
            for g in states:
                m.observe(g)
            play(*states).assert_called_once_with("new", tuple(g["button"]), "farm")

    def test_opponent_attack_in_defence_and_new_target(self):
        m = remember(frame([["9C", "JC"], ["9D", None]], action="take"))
        states = [
            frame([["?C", "JC"], ["9D", None]], action="take", shift=i) for i in (0, 2)
        ]
        for g in states:
            m.observe(g)
            self.assertEqual(g["restored_table"], ["9C"])
        play(*states).assert_called_once_with(
            "new", (*g["centers"]["JD"], *g["targets"]["9D"]), "farm"
        )
        fresh = frame([["9C", "JC"], ["9S", None]], action="take")
        self.assertIsNone(
            turns.confirm_defence(states[0], turns.turn(states[0]), fresh)
        )

    def test_uncovered_attack_requires_a_unique_match_and_current_location(self):
        m = remember(frame([["9D", None]], action="take"))
        g = frame([["?D", None]], action="take")
        point = g["board_check"]["targets"]["?D"]
        m.observe(g)
        self.assertEqual(turns.turn(g), (*g["centers"]["JD"], *point))
        m = remember(frame([["9D", None], ["9C", None]], action="take"))
        g = frame([["9?", None], ["9C", None]], action="take")
        m.observe(g)
        self.assertNotIn("restored_table", g)

    def test_never_replace_a_new_face_or_resurrect_a_discard(self):
        for bad in (
            frame(broken=True),
            frame([["9C", "??"], ["9D", "QD"]]),
            frame([["9C", "?D"], ["9D", "QD"]]),
            frame([["9C", "KC"], ["9D", "QD"]]),
            frame(hand=["AS", "7C", "KS", "9H"]),
            frame([["9C", "?C"], ["9S", "QS"]]),
        ):
            threw().observe(bad)
            self.assertNotIn("restored_table", bad)
        for card in ("9C", "JC", "9D", "QD"):
            m = threw()
            m.out.add(card)
            g = frame()
            m.observe(g)
            self.assertIsNone(turns.turn(g))

    def test_reset_and_insufficient_evidence(self):
        for mode in (
            "empty",
            "epoch",
            "role",
            "stock",
            "button",
            "phone",
            "one",
            "rejected",
            "lead",
            "ready",
        ):
            with self.subTest(mode=mode):
                m = threw(rejected=mode == "rejected")
                if mode == "empty":
                    m.observe(frame([], action="wait"))
                if mode == "role":
                    m.observe(frame([["9C", None]], action="take"))
                if mode == "lead":
                    m.observe(frame([], action="lead"))
                if mode == "ready":
                    m.observe({"phase": "table", "action": "ready"})
                if mode == "button":
                    m.played(frame(PAIR, BEFORE), (204, 2104))
                if mode == "phone":
                    m = strategy.TableMemory()
                if mode == "one":
                    before = frame(PAIR, BEFORE)
                    m = remember(before, 1)
                    m.played(before, turns.turn(before))
                g = frame()
                if mode == "stock":
                    g["stock_empty"] = True
                m.observe(g, epoch=int(mode == "epoch"))
                self.assertIsNone(turns.turn(g))

    def test_second_frame_changes_cancel_throw(self):
        m = threw()
        a, b = frame(), frame([["9C", "KC"], ["9D", "QD"]])
        m.observe(a)
        m.observe(b)
        self.assertIsNotNone(turns.turn(a))
        self.assertIsNone(turns.confirm_throw(a, turns.turn(a), b))

    def test_multiple_suits_and_ranks_and_ink(self):
        for suit in cards.SUITS:
            for rank in cards.RANKS[1:]:
                other = cards.SUITS[(cards.SUITS.index(suit) + 1) % 4]
                old = rank + suit
                shown = "6" + suit
                hand = [r + other for r in "6789"]
                first = view(" ".join(hand), [[shown, old]], trump="H")
                m = remember(first)
                g = frame([[shown, "?" + suit]], hand)
                m.observe(g)
                self.assertEqual(g["restored_table"], [old])
                bad = frame([[shown, rank + "?"]], hand)
                bad["board_check"]["ink"][rank + "?"] = "CS" if suit in "HD" else "HD"
                m.observe(bad)
                self.assertNotIn("restored_table", bad)
