"""Public observations, information sets and reproducible search. No live I/O."""
import random
from unittest import TestCase
from unittest.mock import patch

import draw_phase
import ismcts
import live_turns
import opponent_model
import strategy
from endgame import INDEX
from test_count_cards import view


class PublicEvidence(TestCase):
    def test_refusal_is_soft_and_later_throws_are_not_refusals(self):
        memory = strategy.TableMemory()
        first = view("pass", ("7H", None))
        memory.observe(first)
        belief = dict(first["opponent_belief"])
        self.assertTrue(0 < belief["QH"] < belief["QC"] < 1)
        self.assertNotIn("6H", belief)
        for _ in range(3):
            again = view("pass", ("7D", None), ("7H", None))
            memory.observe(again)
            self.assertEqual(again["opponent_belief"], first["opponent_belief"])
        lead = view("lead")
        memory.observe(lead)
        self.assertEqual(set(lead["opponent_known"]), {"7D", "7H"})
        self.assertNotIn("QD", dict(lead["opponent_belief"]))

    def test_trump_instead_of_plain_and_decay(self):
        m = strategy.TableMemory()
        g = view("done", ("6D", "6C"))
        m.observe(g)
        before = dict(g["opponent_belief"])["TD"]
        self.assertLess(before, 1)
        for _ in range(3):
            m.observe(g)
            self.assertEqual(dict(g["opponent_belief"])["TD"], before)
        new = view("take", ("7H", None))
        m.observe(new)
        after = dict(new["opponent_belief"])["TD"]
        self.assertTrue(before < after < 1)
        m.observe(view("lead"), epoch=1)
        self.assertFalse(m.belief.snapshot())

    def test_only_confirmed_responses_and_independent_phones(self):
        a, b = strategy.TableMemory(), strategy.TableMemory()
        for change in ({"uncertain": True}, {"restored_table": ("QC",)}, {"suspect_cover": True}):
            a.observe(dict(view("done", ("7H", "QC")), **change))
        self.assertFalse(a.belief.snapshot())
        a.observe(view("done", ("7H", "QC")))
        self.assertTrue(a.belief.snapshot())
        self.assertFalse(b.belief.snapshot())
        a.observe({"phase": "profile"})
        self.assertFalse(a.belief.snapshot())

    def test_known_cards_override_soft_evidence(self):
        bit = INDEX["H"][0]
        deals = [(bit["9D"] | bit["AS"], ()), (bit["9D"] | bit["QS"], ())]
        w = opponent_model.likelihoods(deals, (("AS", 0.1), ("9D", 0.1)), bit, ["AS", "QS"])
        self.assertLess(w[0], w[1])
        self.assertGreater(w[0], 0)
        self.assertFalse(opponent_model.likelihoods(deals, (("9D", 0.1),), bit, ["AS", "QS"]))

    def test_final_visible_attack_before_refill(self):
        m = strategy.TableMemory()
        m.observe(view("lead"))
        piles = [(a, None) for a in ("6D", "6H", "6C", "6S", "7D")]
        # Continue a valid six-attack sequence with a covered first card.
        piles[0] = ("6D", "7C")
        m.observe(view("pass", *piles, hand=("7S",)))
        m.observe(view("pass", *piles, ("7S", None), hand=()))
        nxt = view("lead", hand=("AS", "KS", "8D", "9C", "8C", "9H"))
        m.observe(nxt)
        self.assertEqual(nxt["opponent_count"], 12)
        self.assertIn("7S", nxt["opponent_known"])
        other = strategy.TableMemory()
        other.observe(view("pass", *piles, ("7S", None), hand=()))
        self.assertFalse(other.pickup)


class InformationSetSearch(TestCase):
    def test_legal_availability_and_backpropagation(self):
        t = ismcts.Tree(8)
        for mask in (2, 4, 2):
            t.begin([1], {1: 0})
            self.assertEqual(t.choose(mask, False, mask, -1), mask)
            t.backup(5, 3)
        edge = t.root.children[1]
        self.assertEqual((edge.visits, edge.total), (3, 6))
        self.assertEqual(edge.children[2].available, 2)
        self.assertEqual(edge.children[4].available, 1)

    def test_information_set_shares_replies_across_worlds(self):
        def simulate(move, hand, stock, tree):
            # Neither the root nor the branch key receives the private deal.
            reply = tree.choose(hand, False, hand & -hand, -1)
            return 15 if move == 1 and reply == 8 else -18 if move == 1 else 1

        args = ([1, 2], [(4, ()), (8, ())], [9, 1], {1: (0, 0), 2: (0, 0)},
                {1: 0, 2: 0}, simulate, 6, 96)
        scores = ismcts.refine(*args)
        self.assertGreater(scores[2], scores[1])
        self.assertEqual(scores, ismcts.refine([2, 1], *args[1:]))

    def test_two_frames_same_move_and_cache_includes_belief(self):
        hand = ("KH", "6H", "9C", "7D", "6D", "TS")
        known = ("8H", "9H", "TH", "9S")
        unknown = ("8C", "AC", "AS", "8D", "JD", "6S", "KS", "AH")
        out = tuple(sorted(strategy.PACK.difference(hand, known, unknown)))
        ev = (("AS", 0.25),)
        state = random.getstate()
        draw_phase.advance.cache_clear()
        with patch("ismcts.refine", wraps=ismcts.refine) as search:
            a = draw_phase.advance(hand, "C", out, known, (), hand, belief=ev)
            self.assertEqual(a, draw_phase.advance(hand, "C", out, known, (), hand, belief=ev))
            self.assertEqual(search.call_count, 1)
            draw_phase.advance(hand, "C", out, known, (), hand)
            self.assertEqual(search.call_count, 2)
        draw_phase.advance.cache_clear()
        b = draw_phase.advance(hand[::-1], "C", out[::-1], known[::-1], (), hand[::-1], belief=ev)
        self.assertEqual(a, b[::-1])
        self.assertEqual(random.getstate(), state)

    def test_no_search_on_unknown_stock_or_impossible_world(self):
        with patch("ismcts.refine", side_effect=AssertionError("not a draw decision")):
            g = view("take", ("6D", None))
            g["stock_empty"] = None
            self.assertEqual(len(live_turns.turn(g)), 4)
            self.assertFalse(draw_phase.advance(("AS", "KS"), "C", (), ("AS",), (),
                                                 ("AS", "KS"), held=6))
