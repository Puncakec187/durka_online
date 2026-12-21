"""Only fully observed, public cards can constrain a possible deal."""

from unittest import TestCase
from unittest.mock import patch

import draw_phase
import live_turns
import strategy
from cards import visible_moves


def view(action, *piles, hand=("AS", "KS", "8D", "9C", "7C", "9H")):
    return {
        "phase": "table",
        "hand": list(hand),
        "action": action,
        "piles": [list(pair) for pair in piles],
        "trump": "C",
        "uncertain": False,
        "stock_empty": False,
        "moves": visible_moves(hand, piles, "C", action),
        "centers": {c: [100 + 50 * i, 1700] for i, c in enumerate(hand)},
        "targets": {a: [400 + 60 * i, 720] for i, (a, _) in enumerate(piles)},
        "button": [200, 2100],
    }


class Counting(TestCase):
    def test_returned_cover_and_last_throw_count_once(self):
        m = strategy.TableMemory()
        first = (("6H", "7H"), ("6S", None))
        for _ in range(2):
            m.observe(view("pass", *first))
            m.observe(view("wait", *first, ("6D", None)))
        self.assertFalse(m.known or m.out)
        for _ in range(2):
            state = view("lead")
            m.observe(state)
            self.assertEqual(set(state["opponent_known"]), {"6H", "7H", "6S", "6D"})
            self.assertEqual(state["opponent_count"], 9)
            self.assertFalse(m.out)
        done = view("done", ("6C", "8C"), hand=("AS", "KS", "8D", "9C", "7C", "9H"))
        m.observe(done)
        self.assertEqual(done["opponent_count"], 8)
        m.observe(view("take", ("6S", None), hand=("AS", "KS", "8D", "9C", "9H", "AH")))
        self.assertNotIn("6S", m.known)

    def test_repeated_pickups_and_our_own_take(self):
        m = strategy.TableMemory()
        for rank in ("6", "7"):
            m.observe(view("pass", (rank + "S", None), (rank + "H", None)))
            m.observe(view("lead"))
        m.observe(view("done", ("6D", "7D")))
        a = view("take", ("6S", None))
        m.observe(a)
        self.assertEqual(a["opponent_count"], 8)
        self.assertNotIn("6S", a["opponent_known"])
        b = view("take", ("7H", None), hand=(*a["hand"], "6S", "6H"))
        m.observe(b)
        self.assertEqual(b["opponent_count"], 6)
        self.assertEqual(b["opponent_known"], ("7S",))
        self.assertEqual(set(b["discarded"]), {"6D", "7D"})
        x = view("lead")
        m.observe(x, epoch=1)
        self.assertEqual(x["opponent_count"], 6)
        self.assertFalse(x["opponent_known"])

    def test_unrelated_or_uncertain_wait_does_not_inflate_pickup(self):
        m = strategy.TableMemory()
        m.observe(view("pass", ("6H", None)))
        m.observe(dict(view("wait", ("6H", None), ("6S", None)), uncertain=True))
        m.observe(view("wait", ("7H", None)))
        a = view("lead")
        m.observe(a)
        self.assertEqual(a["opponent_count"], 7)
        self.assertEqual(a["opponent_known"], ("6H",))

    def test_our_last_cover_before_immediate_new_lead(self):
        for rejected, unchanged in [(False, False), (True, False), (False, True)]:
            m = strategy.TableMemory()
            for _ in range(2):
                g = view("take", ("7D", None))
                m.observe(g)
            point = (*g["centers"]["8D"], *g["targets"]["7D"])
            m.played(g, point, rejected=rejected)
            self.assertFalse(m.out)
            nxt = view(
                "lead",
                hand=tuple(c if c != "8D" or unchanged else "AD" for c in g["hand"]),
            )
            m.observe(nxt)
            self.assertEqual(m.out, set() if rejected or unchanged else {"7D", "8D"})

    def test_last_throw_before_instant_pickup(self):
        for rejected in [False, True]:
            m = strategy.TableMemory()
            for _ in range(2):
                g = view("pass", ("8S", None))
                m.observe(g)
            m.played(g, (*g["centers"]["8D"], 800, 960), rejected=rejected)
            nxt = view("lead", hand=("AS", "KS", "7H", "9C", "7C", "9H"))
            m.observe(nxt)
            self.assertEqual(m.known, {"8S"} if rejected else {"8S", "8D"})
            self.assertEqual(nxt["opponent_count"], 7 if rejected else 8)

    def test_throw_carries_opponent_info_into_draws(self):
        g = view("done", ("6H", "8H"))
        g.update(
            discarded=("6S", "7S", "8S", "9S", "TS", "JS", "QS", "6D", "7D", "9D"),
            opponent_known=("KD", "KH"),
            opponent_count=8,
        )
        with patch("draw_phase.advance", return_value=()) as run:
            live_turns.turn(g)
        self.assertEqual(run.call_args.args[3], ("KD", "KH"))
        self.assertEqual(run.call_args.kwargs["held"], 8)

    def test_invalid_assignments_never_enter_simulation(self):
        h = ("7D", "7C", "9C", "KS", "JS", "AH")
        rest = ("AC", "QC", "QD", "6H", "8D", "6C", "JD", "6S")
        out = tuple(strategy.PACK.difference(h, rest))
        for bad in [("AH",), ("7H",), ("AC", "QC", "6C")]:
            self.assertFalse(draw_phase.advance(h, "C", out, bad, (), h, held=7))
        self.assertFalse(draw_phase.advance(h, "C", out, (), (), h, held=8))
        self.assertEqual(
            len(draw_phase.advance(h, "C", out, ("QC",), (), h, held=7)), 6
        )
