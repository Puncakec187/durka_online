"""Two-frame decisions on a packed table, a lost suit and an unreadable hand."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from test_parallel_replay import play
from test_recovery_turns import screen
from test_throw_in import attack

import cards
import live_phone
import live_turns as turns
import strategy
import table_view as tv

TAP = (204, 2104)


def packed(suits="CDHS", action="done"):
    t, a, b, d = suits
    piles = [[r + a, r + t] for r in "6789T"]
    g = attack("6" + b + " A" + d, piles, action)
    g.update(
        trump=t,
        stock_empty=False,
        throw_target=None,
        targets={x: [120 + i * 150, 600] for i, (x, _) in enumerate(piles)},
    )
    return g


def recover(g, **updates):
    opts = {"trump": "H", "discarded": (), "expected": set(g["hand"]), "stalled": True}
    with patch.object(tv, "read_table", return_value=deepcopy(g)):
        return tv.recover_frame(object(), g, **{**opts, **updates})


class StalledActions(TestCase):
    def test_packed_position_and_limit(self):
        for i in range(4):
            suits = cards.SUITS[i:] + cards.SUITS[:i]
            for label in turns.THROW_ACTIONS:
                g = packed(suits, label)
                m = strategy.TableMemory()
                m.observe(g)
                self.assertEqual(g["attack_limit"], 5)
                g["throw_target"] = [550, 810]
                self.assertEqual(turns.turn(g), TAP)
                m.out.update(["Q" + suits[0], "K" + suits[0]])
                m.observe(g)
                self.assertEqual(g["attack_limit"], 6)
                self.assertEqual(len(turns.turn(g)), 4)
                full = dict(g, throw_target=None)
                play(full, deepcopy(full)).assert_called_once_with("new", TAP, "farm")
                self.assertIsNone(turns.confirm_throw(full, TAP, g))
                for edit in (
                    {"button": None},
                    {"uncertain": True},
                    {"targets": {}},
                    {"piles": [*full["piles"][:-1], [full["hand"][0], None]]},
                ):
                    self.assertIsNone(turns.turn({**full, **edit}))

    def test_game_222_no_hard_cap_after_first_discard(self):
        g = attack(
            "AS KH KD",
            [["7C", "KC"], ["7S", "8D"], ["8S", "TD"], ["8C", "JD"], ["JH", "QD"]],
        )
        g.update(
            trump="D", stock_empty=False, targets={a: [100, 300] for a, _ in g["piles"]}
        )
        m = strategy.TableMemory()
        m.trump = "D"
        m.out.update(["6C", "6D"])
        m.observe(g)
        self.assertEqual(len(turns.turn(g)), 4)
        g["throw_target"] = None
        self.assertEqual(turns.confirm_throw(g, turns.turn(g), deepcopy(g)), TAP)
        self.assertIsNone(turns.turn(dict(g, piles=[*g["piles"][:-1], ["JH", None]])))

    def test_no_matching_rank_with_hidden_trump(self):
        for trump in cards.SUITS:
            g = screen(
                ["6D", "8C", "KH", "JS"],
                [["7H", "9H"], ["7S", None]],
                "pass",
                trump="?",
            )
            self.assertIsNone(turns.turn(g))
            first = recover(g, trump=trump)
            self.assertTrue(first["uncertain"])
            self.assertNotIn("centers", first)
            self.assertIsNone(first["stock_empty"])
            play(first, recover(g, trump=trump)).assert_called_once_with(
                "new", TAP, "farm"
            )
            for opts in (
                {"expected": None},
                {"trump": None},
                {"discarded": {"7H"}},
                {"expected": {"6D"}},
            ):
                self.assertIsNone(turns.turn(recover(g, **opts)))
            for rank in "79":
                self.assertIsNone(
                    turns.turn(recover(dict(g, hand=[rank + "C", *g["hand"][1:]])))
                )
            self.assertIsNone(turns.confirm_throw(first, TAP, g))

    def test_unreadable_hand_does_not_authorize_an_immediate_take(self):
        raw = screen(["AD"], [["JC", None]], "take", fan=[(310, 716, "AD")], trump="H")
        for options in ({"stalled": False}, {"trump": "S"}, {"discarded": {"JC"}}):
            self.assertNotIn("fallback_take", recover(raw, **options))
        g = recover(raw)
        self.assertIsNone(turns.turn(g))
        p = object.__new__(live_phone.Port)
        p.link = Mock(interrupted=False, epoch=1)
        p.memory = strategy.TableMemory()
        p._read_stall = (123, 0, False)

        def observe(t, state):
            fresh = deepcopy(state)
            with patch("live_phone.time.monotonic", return_value=t):
                p._check_stalled_defence(fresh)
            return fresh

        for t in (2, 7):
            self.assertIsNone(turns.turn(observe(t, g)))
        moved = dict(g, piles=[["QC", None]])
        self.assertIsNone(turns.turn(observe(8, moved)))
        self.assertIsNone(turns.turn(observe(9, g)))
        first = observe(15, g)
        self.assertIsNone(turns.confirm_defence(first, TAP, moved))
        play(first, observe(16, g)).assert_called_once_with("new", TAP, "farm")
        p.link.interrupted = True
        self.assertIsNone(turns.turn(observe(18, g)))
        p.link.interrupted = False
        self.assertIsNone(turns.turn(observe(19, g)))
        self.assertIsNone(turns.turn(observe(30, dict(g, moves=[{"kind": "cover"}]))))
