"""Several cards can arrive before the first defence gesture."""

from random import Random
from unittest import TestCase
from unittest.mock import patch

import live_turns as turns
from cards import RANKS, SUITS, beats, visible_moves


def position(hand, attacks):
    piles = [[a, None] for a in attacks]
    return {
        "phase": "table",
        "action": "take",
        "uncertain": False,
        "stock_empty": False,
        "trump": "H",
        "hand": hand,
        "piles": piles,
        "centers": {c: [60 + 95 * i, 1730] for i, c in enumerate(hand)},
        "targets": {a: [110 + 150 * i, 890] for i, a in enumerate(attacks)},
        "moves": visible_moves(hand, piles, "H", "take"),
        "button": [206, 2100],
    }


def cost(cards, trump):
    return (
        -len(cards),
        sum(c[1] == trump for c in cards),
        sum(RANKS.index(c[0]) for c in cards),
    )


def exhaustive(hand, attacks, trump):
    """Independent oracle, skip or cover each attack with any unused card."""
    if not attacks:
        yield ()
        return
    head, *rest = attacks
    yield from exhaustive(hand, rest, trump)
    for c in hand:
        if beats(c, head, trump):
            for other in exhaustive(hand - {c}, rest, trump):
                yield (c, *other)


class MultiCover(TestCase):
    def test_equal_answers_spend_low_card_before_paired_rank(self):
        state = position(["7D", "8D", "8C", "9S", "TS", "6H"], ["6D", "6S"])
        self.assertEqual(turns.turn(state), (60, 1730, 110, 890))
        # A newly thrown card invalidates the previously computed drag.
        changed = position(state["hand"], ["6D", "6S", "6C"])
        self.assertIsNone(turns.confirm_defence(state, turns.turn(state), changed))

    def test_preserve_trumps_even_if_higher_non_trumps_needed(self):
        hand = ["AH", "KD", "6H", "AD", "KC", "7C", "8H"]
        attacks = ["QD", "6D", "6C", "QC"]
        plan = dict(turns._cover_plan(hand, attacks, "H"))
        self.assertEqual(set(plan), set(attacks))
        self.assertEqual(set(plan.values()), {"AD", "KD", "7C", "KC"})
        self.assertTrue(all(beats(c, a, "H") for a, c in plan.items()))

    def test_one_trump_for_each_forced_target(self):
        plan = turns._cover_plan(["KH", "6H", "AS", "AH"], ["QH", "QS", "QC"], "H")
        self.assertEqual(dict(plan), {"QH": "KH", "QS": "AS", "QC": "6H"})

    def test_impossible_full_cover_still_returns_a_legal_drag(self):
        state = position(["7S", "6C"], ["QD", "6S"])
        self.assertEqual(turns.turn(state), (60, 1730, 260, 890))
        self.assertEqual(turns.turn(position(["7S", "6C"], ["QD", "QS"])), (206, 2100))

    def test_rejection_partial_observation_and_single_attacks_keep_own_policy(self):
        state = position(["7D", "8D", "8C", "9S", "TS", "6H"], ["6D", "6S"])
        with patch.object(turns, "_cover_plan", side_effect=AssertionError):
            rejected = dict(state, rejected_card="7D", replan=1)
            self.assertEqual(turns.turn(rejected), (155, 1730, 110, 890))
            self.assertIsNone(turns.turn(dict(state, uncertain=True)))
            self.assertIsNone(turns.turn(dict(state, targets={})))
            self.assertIsNotNone(turns.turn(position(["7D", "8D"], ["6D"])))

    def test_against_exhaustive_search_with_varied_fans_and_trumps(self):
        rng = Random(749521)
        pack = [r + s for s in SUITS for r in RANKS]
        for trump in SUITS:
            for size in range(2, 7):
                for _ in range(32):
                    deal = rng.sample(pack, size + rng.randint(1, 7))
                    attacks, hand = deal[:size], deal[size:]
                    plan = turns._cover_plan(hand, attacks, trump)
                    used = [c for _, c in plan]
                    self.assertEqual(len(plan), len(dict(plan)))
                    self.assertEqual(len(plan), len(set(used)))
                    self.assertTrue(
                        all(
                            a in attacks and c in hand and beats(c, a, trump)
                            for a, c in plan
                        )
                    )
                    expected = min(
                        cost(cards, trump)
                        for cards in exhaustive(set(hand), attacks, trump)
                    )
                    self.assertEqual(
                        cost(used, trump), expected, (hand, attacks, trump)
                    )
