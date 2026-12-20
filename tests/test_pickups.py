"""Regression positions for two-sided pickup search with no stock."""

from itertools import permutations
from unittest import TestCase
from unittest.mock import patch

import cards
import endgame
import strategy
import strategy_eval


class VoluntaryPickup(TestCase):
    def test_only_one_lead_forces_a_win_against_voluntary_pickups(self):
        hand = ["7C", "AS", "QC", "6D"]
        other = ["AH", "9S", "8C", "6C"]
        out = strategy.PACK.difference(hand, other)
        # A defender who takes strategically refutes the tempting 6D.
        with patch.object(endgame, "MODELS", ((3, 8000),)):
            self.assertEqual(
                endgame.scores(hand, other, "S", hand),
                {"7C": -2, "AS": -2, "QC": 2, "6D": -2},
            )
        self.assertEqual(strategy.plan(hand, "S", True, out), "QC")
        self.assertEqual(strategy.plan(hand[::-1], "S", True, out), "QC")

    def test_cover_to_win_instead_of_taking_to_lose(self):
        hand = ["6H", "6C", "7D"]
        other = ["TC", "6D"]
        out = strategy.PACK.difference(hand, other, ["JD"])
        self.assertEqual(
            strategy.plan(
                hand, "H", True, out, defending=("JD",), options=["6H"], allow_take=True
            ),
            "6H",
        )

    def test_no_partial_adversarial_scores(self):
        hand = ["7C", "AS", "QC", "6D"]
        other = ["AH", "9S", "8C", "6C"]
        with patch.object(endgame, "MODELS", ((3, 1),)):
            self.assertEqual(endgame.scores(hand, other, "S", hand), {})

    def test_suit_permutations_preserve_the_forced_lead(self):
        for suits in permutations(cards.SUITS):
            rename = str.maketrans(cards.SUITS, "".join(suits))
            hand = "7C AS QC 6D".translate(rename).split()
            other = "AH 9S 8C 6C".translate(rename).split()
            out = strategy.PACK.difference(hand, other)
            self.assertEqual(strategy.plan(hand, suits[3], True, out), hand[2])

    def test_last_card_wins_before_a_possible_reply(self):
        with patch.object(endgame, "MODELS", ((3, 5000),)):
            for trump in cards.SUITS:
                lead, reply = "6" + trump, "7" + trump
                self.assertEqual(
                    endgame.scores([lead], [reply], trump, [lead]), {lead: 2}
                )
                self.assertEqual(
                    endgame.scores([reply], [lead], trump, [reply]), {reply: 2}
                )
                self.assertEqual(
                    endgame.scores([lead, "8" + trump], [reply], trump, [lead]),
                    {lead: -2},
                )

    def test_paired_deals_always_have_one_winner(self):
        for seed in range(300):
            self.assertIn(strategy_eval.duel(seed, "pairs", "careful"), (-1, 1))

    def test_last_throw_wins_before_the_defender_can_cover(self):
        with patch("endgame.scores", side_effect=AssertionError("Already out")):
            self.assertEqual(
                strategy.throw_in(
                    ["6C"],
                    ["6C"],
                    "C",
                    True,
                    False,
                    piles=[["6S", "TS"]],
                    discarded=strategy.PACK.difference(["6S", "TS", "6C", "7C"]),
                ),
                "6C",
            )
