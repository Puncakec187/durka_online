"""Short-budget decisions when the stock has run out."""

from unittest import TestCase
from unittest.mock import patch

import endgame
import strategy
from cards import SUITS


class WinProof(TestCase):
    def test_solved_attack_survives_cutoff_on_later_choice(self):
        for i in range(len(SUITS)):
            mapping = str.maketrans(SUITS, SUITS[i:] + SUITS[:i])
            hand = [c.translate(mapping) for c in ("8D", "6C", "6H", "TD")]
            other = [c.translate(mapping) for c in ("TC", "6S", "KH", "QH")]
            trump = "C".translate(mapping)
            with self.subTest(trump=trump):
                with (
                    patch.object(endgame, "MODELS", ((3, 5000),)),
                    patch.object(endgame, "WEIGHTS", (1,)),
                ):
                    full = endgame.scores(hand, other, trump, hand)
                self.assertEqual(list(full.values()), [1, -1, -1, -1])
                with (
                    patch.object(endgame, "MODELS", ((3, 5),)),
                    patch.object(endgame, "WEIGHTS", (1,)),
                ):
                    limited = endgame.scores(hand, other, trump, hand)
                    self.assertEqual(limited.get(hand[0]), 1)
                    self.assertTrue(all(limited[c] <= 0 for c in hand[1:]))
                    out = strategy.PACK.difference(hand, other)
                    self.assertEqual(strategy.plan(hand, trump, True, out), hand[0])
                if i == 0:
                    self.assertIn(0, limited.values())

    def test_proof_wins_even_against_unanimous_heuristics(self):
        self.assertGreater(endgame.WEIGHTS[-1], 2 * sum(endgame.WEIGHTS[:-1]))

    def test_incomplete_search_without_proof_returns_no_scores(self):
        hand = ["TD", "6H", "6C", "8D"]
        other = ["TC", "6S", "KH", "QH"]
        with patch.object(endgame, "MODELS", ((3, 1),)):
            self.assertEqual(endgame.scores(hand, other, "C", hand), {})

    def test_matching_attacks_only_win_when_enough_slots_remain(self):
        # Both eights match the board. With a single free slot the
        # defender covers, leads their last card and wins immediately.
        hand = ["8D", "8H"]
        other = ["KD", "KH"]
        with patch.object(endgame, "MODELS", ((3, 500),)):
            for slots, win in ((2, True), (1, False)):
                scores = endgame.scores(
                    hand, other, "C", hand, ("8S", "9S"), slots=slots
                )
                self.assertEqual([x > 0 for x in scores.values()], [win, win])
