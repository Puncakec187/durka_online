"""Strategy-only tests. No accounts, phone traffic or image recognition."""
from unittest import TestCase
from unittest.mock import patch

import draw_phase
import live_turns
import strategy
import strategy_tournament as arena
from test_count_cards import view


class ForecastTests(TestCase):
    def test_sure_trump_throw_beats_a_small_sample_advantage(self):
        hand = ("7D", "8D", "9D", "JD", "KD", "6S")
        with patch("draw_phase.advance", return_value=(0, 0.6, 0, 0, 0)):
            card = strategy.plan(
                hand, "C", False, (), defending=("6D",), options=hand[:-1],
                held=5, known=("8C",),
            )
        self.assertNotEqual(card, "8D")

    def test_cover_considers_what_can_answer_the_next_throw(self):
        hand = ("8D", "9D", "9H", "KS", "TH", "7S")
        table = ("7D",)
        known = ("9S",)
        def risk(card):
            return strategy._exposure(hand, "C", table, (), known, card)
        self.assertGreater(risk("9D"), risk("8D"))
        self.assertEqual(strategy._exposure(hand, "C", ("6D",) * 9, (), known, "8D"), 0)

    def test_first_bout_and_options_order(self):
        hand = ("6C", "7H", "8D", "9S", "TD", "6H")
        choices = ("6C", None)
        def score(opts):
            return draw_phase.advance(hand, "C", (), (), ("KD",), opts, held=5)
        first = score(choices)
        self.assertEqual(len(first), 2)
        draw_phase.advance.cache_clear()
        self.assertEqual(first, score(choices[::-1])[::-1])
        self.assertFalse(draw_phase.advance(hand, "C", (), (), ("KD",), choices, held=4))

    def test_dont_take_if_the_screen_is_unconfirmed(self):
        hand = ("AC", "7H", "8D", "9S", "TD", "6H")
        state = view("take", ("KD", None), hand=hand)
        state["opponent_count"] = 5
        with patch("draw_phase.advance", return_value=(12, -9)):
            self.assertEqual(len(live_turns.turn(state)), 4)
        with patch("draw_phase.advance", return_value=(-9, 12)):
            self.assertEqual(live_turns.turn(state), tuple(state["button"]))
            self.assertEqual(len(live_turns.turn(dict(state, restored_card="7H"))), 4)

    def test_same_opponent_response_votes_once_and_resets(self):
        m = strategy.TableMemory()
        for _ in range(3):
            first = view("pass", ("6H", None))
            m.observe(first)
            self.assertNotIn("trump_style", first)
        m.observe(view("lead"))
        second = view("pass", ("7H", None))
        m.observe(second)
        self.assertEqual(second["trump_style"], -2)
        m.observe({"phase": "profile"})
        new = view("lead")
        m.observe(new)
        self.assertNotIn("trump_style", new)

    def test_one_missing_pair_is_not_perfect_information(self):
        hand = ("7D", "9D", "KC")
        unknown = ("8S", "9S", "8H", "KH", "QH", "QS", "AD", "JC")
        out = strategy.PACK.difference(hand, unknown, ("6D",))
        m = strategy.TableMemory()
        m.observe(view("lead"))
        m.out.update(out)
        s = dict(view("take", ("6D", None), hand=hand), stock_empty=True)
        m.observe(s)
        self.assertLess(s["opponent_count"], len(unknown))
        with patch("endgame.scores", side_effect=AssertionError("not a proven hand")):
            known = ("8S",)
            with patch("strategy._projection", return_value=0) as projection:
                card = strategy.plan(
                    hand, "C", True, out, defending=("6D",), options=hand,
                    known=known, held=6, allow_take=True,
                )
            self.assertIn(card, hand)
            self.assertTrue(projection.called)
            for call in projection.call_args_list:
                self.assertIn("8S", call.args[1])
                self.assertEqual(len(call.args[1]), 6)

    def test_tuning_excludes_validation_deals(self):
        with patch.object(arena, "compare") as run:
            run.side_effect = [{"candidate_wins": w} for w in (3, 5, 2, 4, 1)]
            result = arena.tune(start=100, deals=5)
        self.assertEqual(result["selected"], arena.TRIALS[1])
        self.assertEqual([x.kwargs["start"] for x in run.call_args_list],
                         [100, 100, 100, 100, 105])
