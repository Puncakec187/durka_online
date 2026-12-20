from unittest import TestCase

import live_turns as turns
import strategy
from cards import visible_moves


def attack(hand, card="KD"):
    piles = [[card, None]]
    return {
        "phase": "table",
        "action": "take",
        "hand": hand,
        "piles": piles,
        "trump": "C",
        "button": [204, 2104],
        "stock_empty": False,
        "uncertain": False,
        "targets": {card: [500, 930]},
        "centers": {c: [100 + 50 * i, 1700] for i, c in enumerate(hand)},
        "moves": visible_moves(hand, piles, "C", "take"),
    }


class Tactics(TestCase):
    def test_large_endgame_looks_past_pair_and_respects_card_order(self):
        hand = ["JH", "7S", "9C", "9D", "JC", "7C"]
        other = ["8H", "AH", "QH", "KC", "6D", "TS", "8D"]
        out = strategy.PACK.difference(hand, other)
        self.assertEqual(strategy._late_scores(hand, other, "H", hand), {})
        scores = strategy._continuations(hand, other, "H", hand)
        self.assertEqual(set(scores), set(hand))
        self.assertEqual(scores["7S"], 100)
        self.assertLess(scores["9D"], 0)
        self.assertEqual(
            scores, strategy._continuations(hand, other[::-1], "H", hand[::-1])
        )
        choice = strategy.plan(hand, "H", True, out)
        self.assertEqual(scores[choice], 100)
        self.assertEqual(
            strategy.plan(hand, "H", None, out), strategy.opening(hand, "H", None, out)
        )

    def test_final_attack_wins_before_a_cover_or_pickup(self):
        evaluate = strategy._continuations
        self.assertEqual(evaluate(["7C"], ["8C"], "H", ["7C"]), {"7C": 100})
        self.assertEqual(evaluate(["7C", "9S"], ["8C"], "H", ["7C"]), {"7C": -100})
        self.assertEqual(evaluate(["7C"], ["6C"], "H", ["7C"]), {"7C": 100})
        self.assertEqual(
            evaluate(["7C"], ["8C"], "H", ["7C"], ("7S",), taking=True, room=1),
            {"7C": 100},
        )

    def test_search_skips_incomplete_history_with_too_many_candidates(self):
        cards = sorted(strategy.PACK)
        self.assertEqual(
            strategy._continuations(cards[:6], cards[6:], "H", cards[:6]), {}
        )

    def test_keep_trump_only_on_confirmed_high_attack(self):
        hand = ["AC", "7H", "8D", "9S", "TD", "6H"]
        g = attack(hand)
        tap = turns.turn(g)
        self.assertEqual(tap, (204, 2104))
        self.assertEqual(turns.confirm_defence(g, tap, attack(hand)), tap)
        for edit in (
            {"stock_empty": True},
            {"stock_empty": None},
            {"restored_card": "7H"},
            {"discarded": tuple(range(24))},
        ):
            changed = {**g, **edit}
            self.assertEqual(len(turns.turn(changed)), 4)
            self.assertIsNone(turns.confirm_defence(g, tap, changed))
        self.assertEqual(turns.turn(attack(hand, "TH"))[:2], (100, 1700))
        self.assertEqual(turns.turn(attack([*hand, "AD"]))[:2], (400, 1700))

    def test_rank_with_fewer_possible_replies(self):
        kw = {"options": ["8H", "9H"], "defending": ("7H",)}
        self.assertEqual(strategy.plan(["8H", "9H"], "C", False, (), **kw), "8H")
        self.assertEqual(strategy.plan(["8H", "9H"], "C", False, ("9D",), **kw), "9H")
