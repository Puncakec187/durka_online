from unittest import TestCase

import draw_phase
import strategy


class DrawCover(TestCase):
    def cover(self, hand, *, known=(), empty=False):
        return strategy.plan(
            hand, "C", empty, (), options=["8D", "9D"], defending=("7D",), known=known
        )

    def test_holding_the_trump_nine_does_not_limit_plain_nines(self):
        self.assertEqual(self.cover(["8D", "9D", "7C", "9C"]), "8D")

    def test_known_eight_can_force_another_cover(self):
        hand = ["8D", "9D", "TH"]
        self.assertEqual(self.cover(hand), "8D")
        self.assertEqual(self.cover(hand, known=("8H",)), "9D")
        self.assertEqual(self.cover(hand, known=("8H",), empty=None), "8D")

    def test_estimation_is_reproducible_after_a_pickup(self):
        hand = ("KH", "6H", "9C", "7D", "6D", "TS")
        known = ("8H", "9H", "TH", "9S")
        unknown = ("8C", "AC", "AS", "8D", "JD", "6S", "KS", "AH")
        out = tuple(sorted(strategy.PACK.difference(hand, known, unknown)))
        first = draw_phase.advance(hand, "C", out, known, (), hand)
        self.assertEqual(len(first), len(hand))
        self.assertTrue(all(-38 <= value <= 38 for value in first))
        draw_phase.advance.cache_clear()
        self.assertEqual(
            first,
            draw_phase.advance(hand, "C", out[::-1], known[::-1], (), hand[::-1])[::-1],
        )
