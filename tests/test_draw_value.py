"""Regression checks for the learned evaluation in the last rounds of drawing."""

from unittest import TestCase
from unittest.mock import patch

import draw_phase as draw
import strategy
from cards import RANKS, SUITS
from endgame import INDEX


class DrawValue(TestCase):
    def test_feature_order_and_suit_symmetry(self):
        for trump in SUITS:
            s, u, v = SUITS.replace(trump, "")
            bit, same, covers, prices = INDEX[trump]
            trumps = sum(bit[r + trump] for r in RANKS)
            plain = tuple(sum(bit[r + p] for r in RANKS) for p in (s, u, v))
            h = bit["6" + s] | bit["6" + u] | bit["A" + trump]
            opp = bit["7" + s] | bit["6" + trump]
            features = draw._ending_features(
                h, opp, trumps, same, covers, prices, plain
            )
            self.assertEqual(
                features,
                (3, 1, 0, 8, 1, 0, 1, 1, 1, 1, 1, 1, 3, 2, 0, 0, 1, 0, 0, 0, 0),
            )
            self.assertGreater(
                draw._ending_logit(
                    bit["6" + s], opp, trumps, same, covers, prices, plain
                ),
                0,
            )

    def test_only_plain_card_of_pair_is_spent_before_last_draws(self):
        hand = ["QC", "QS", "JS", "8S", "JD", "8H"]
        available = ["QD", "TD", "9H", "6S", "KH", "AD", "7C", "TC"]
        out = sorted(strategy.PACK.difference(hand, available))
        for order in (hand, hand[::-1]):
            self.assertEqual(strategy.plan(order, "S", False, out), "8H")

    def test_choice_between_covers_never_escalates_to_trump(self):
        hand = ["AC", "KS", "6S", "9C", "QC", "7H"]
        table = ("8C",)
        out = tuple(
            strategy.PACK.difference(
                hand, table, ["9D", "JD", "8D", "7C", "TS", "KH", "TC", "7S"]
            )
        )
        with patch("draw_phase.advance", return_value=(-30, 32, -10)) as estimate:
            selected = strategy.plan(
                hand,
                "S",
                False,
                out,
                defending=table,
                options=["9C", "QC", "AC", "6S", "KS"],
            )
        self.assertEqual(selected, "QC")
        self.assertEqual(estimate.call_args.args[5], ("9C", "QC", "AC"))

    def test_do_not_donate_king_before_last_draws(self):
        hand = ["6C", "6D", "8S", "KD", "JD", "AH"]
        unseen = ["9S", "6H", "9C", "TS", "9D", "QS", "TH"]
        out = sorted(strategy.PACK.difference(hand, unseen, ["KC"]))
        self.assertIsNone(
            strategy.throw_in(
                ["KD"], hand, "S", False, True, piles=[["KC", None]], discarded=out
            )
        )
        self.assertEqual(
            strategy.throw_in(
                ["KD"], hand, "S", None, True, piles=[["KC", None]], discarded=out
            ),
            "KD",
        )

    def test_identical_throw_samples_regardless_of_order(self):
        hand = ("6C", "6D", "9D", "KS", "AD")
        table = (("6H", "9H"),)
        out = tuple(sorted(strategy.PACK.difference(hand, table[0])))[:18]
        opts = ("6C", "6D", "9D", None)
        a = draw.advance(hand, "S", out, (), (), opts, table)
        b = draw.advance(hand[::-1], "S", out[::-1], (), (), opts[::-1], table)
        self.assertEqual(len(a), len(opts))
        self.assertEqual(a, b[::-1])

    def test_unreliable_stock_never_bypasses_the_existing_solver(self):
        hand = ("6H", "7D", "KS")
        out = tuple(strategy.PACK.difference(hand, ("8C", "KH", "AS")))
        with patch("draw_phase.advance") as estimate:
            for empty in (True, None):
                self.assertIn(strategy.plan(hand, "S", empty, out), hand)
            estimate.assert_not_called()

    def test_no_hidden_deal_if_only_bottom_trump_is_known(self):
        hand = ("KC", "QC", "7H", "TD", "6H", "AH")
        rest = ("9D", "QD", "6C", "6D", "JC", "9H", "KS", "8D")
        out = tuple(strategy.PACK.difference(hand, rest))
        self.assertEqual(draw.advance(hand, "S", out, ("KS",), (), hand), ())
