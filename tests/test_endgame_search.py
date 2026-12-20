"""Confirm trained tactics use public information and produce legal screen moves."""

import random
from unittest import TestCase
from unittest.mock import patch

import draw_phase
import endgame
import live_turns
import strategy
from cards import visible_moves


class PublicEndgame(TestCase):
    def test_draw_scenarios_repeat_and_never_steal_a_known_card(self):
        hand = ("KH", "6H", "9C", "7D", "6D", "TS")
        # If both remaining trumps are known to have been picked up,
        # the conjecture that there is still stock is inconsistent.
        unknown = ("8H", "9H", "TH", "9S", "AS", "8D", "8C", "TC")
        discarded = tuple(sorted(strategy.PACK.difference(hand, unknown)))
        self.assertFalse(
            draw_phase.advance(hand, "C", discarded, ("8C", "TC"), (), hand)
        )
        state = random.getstate()
        draw_phase.advance.cache_clear()
        a = draw_phase.advance(hand, "C", discarded, ("TC",), (), hand)
        self.assertEqual(len(a), len(hand))
        draw_phase.advance.cache_clear()
        b = draw_phase.advance(hand, "C", discarded, ("TC",), (), hand[::-1])
        self.assertEqual(a, b[::-1])
        self.assertEqual(random.getstate(), state)

    def test_uncertain_stock_never_authorizes_rollouts(self):
        hand = ("KH", "6H", "9C", "7D", "6D", "TS")
        out = tuple(sorted(strategy.PACK.difference(hand)))[:20]
        with patch("draw_phase.advance") as predict:
            self.assertIn(strategy.plan(hand, "C", None, out), hand)
            predict.assert_not_called()

    def test_duplicate_cards_and_missing_suit_disable_search(self):
        self.assertEqual(endgame.scores(["6H"], ["6H"], "C", ["6H"]), {})
        self.assertEqual(endgame.scores(["6H"], ["7?"], "C", ["6H"]), {})

    def test_exact_component_matches_frozen_set_search(self):
        # The previous solver considers all possible covers but no voluntary pickups.
        rng = random.Random(127)
        comparisons = 0
        with patch.object(endgame, "MODELS", ((0, 1200),)):
            for trump in "CDHS":
                for _ in range(60):
                    cards = rng.sample(sorted(strategy.PACK), 6)
                    a, b = cards[:3], cards[3:]
                    slow = strategy._late_scores(a, b, trump, a)
                    fast = endgame.scores(a, b, trump, a)
                    if slow and fast:
                        comparisons += 1
                        self.assertEqual(fast, {c: v * 2 for c, v in slow.items()})
        self.assertGreaterEqual(comparisons, 220)

    def test_no_incomplete_model_scores_or_illegal_cards(self):
        hand = ["TD", "8H", "TC"]
        other = ["JS", "AS", "8C"]
        with patch.object(endgame, "MODELS", ((0, 0), (1, 0), (2, 0))):
            self.assertEqual(endgame.scores(hand, other, "C", hand), {})
            self.assertIn(
                strategy.plan(hand, "C", True, strategy.PACK.difference(hand, other)),
                hand,
            )

    def test_take_only_with_full_information_and_reconfirm(self):
        hand = ["KH", "QC"]
        piles = [["AH", None]]
        # Covering with QC allows QD. Taking keeps a reply to both 6H and QD.
        g = {
            "phase": "table",
            "action": "take",
            "uncertain": False,
            "hand": hand,
            "piles": piles,
            "discarded": tuple(strategy.PACK.difference(hand, ["6H", "QD", "AH"])),
            "trump": "C",
            "stock_empty": True,
            "centers": {"KH": [100, 1800], "QC": [600, 1800]},
            "button": [210, 2100],
            "targets": {"AH": [510, 840]},
            "moves": visible_moves(hand, piles, "C", "take"),
        }
        tap = live_turns.turn(g)
        self.assertEqual(tap, tuple(g["button"]))
        self.assertEqual(live_turns.confirm_defence(g, tap, g), tap)
        for changes in (
            {"restored_card": "KH"},
            {"restored_table": True},
            {"discarded": ()},
            {"moves": []},
            {"rejected_card": "QC"},
            {"stock_empty": None},
        ):
            new = {**g, **changes}
            self.assertEqual(len(live_turns.turn(new)), 4)
            self.assertIsNone(live_turns.confirm_defence(g, tap, new))

    def test_do_not_take_when_cover_wins(self):
        hand = ["8S"]
        out = strategy.PACK.difference(hand, ["6S", "9H"])
        self.assertEqual(
            strategy.plan(
                hand, "D", True, out, defending=("6S",), options=hand, allow_take=True
            ),
            "8S",
        )

    def test_no_automatic_take_when_models_tie(self):
        hand = ["8S", "7H"]
        out = strategy.PACK.difference(hand, ["6S", "9H"])
        with patch("endgame.scores", return_value={None: 0, "8S": 0}):
            self.assertEqual(
                strategy.plan(
                    hand,
                    "D",
                    True,
                    out,
                    defending=("6S",),
                    options=["8S"],
                    allow_take=True,
                ),
                "8S",
            )
