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
