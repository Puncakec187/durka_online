"""Replay gaps in the public history of a single table without a device."""

from unittest import TestCase

from strategy import TableMemory


def frame(action, *piles, trump="C"):
    return {
        "phase": "table",
        "trump": trump,
        "action": action,
        "hand": ["AS", "KS"],
        "centers": {"AS": [100, 1750], "KS": [300, 1750]},
        "piles": [list(pair) for pair in piles],
        "stock_empty": False,
        "uncertain": False,
    }


def history():
    m = TableMemory()
    m.observe(frame("done", ("6D", "7D")))
    m.observe(frame("take", ("6S", None)))
    m.observe(frame("wait", ("6S", "7S")))
    m.observe(frame("lead"))
    m.observe(frame("pass", ("8H", None)))
    m.observe(frame("lead"))
    return m


class PublicHistory(TestCase):
    def test_short_blank_keeps_public_facts_but_no_swipe_or_hand(self):
        for misses in (1, 2):
            m = history()
            lead = frame("lead")
            m.observe(lead)
            m.played(lead, (100, 1750, 540, 960))
            self.assertIsNotNone(m.own.pending)
            self.assertTrue(m.hand.confirmed)
            for _ in range(misses):
                m.observe({"phase": "unknown"})
            self.assertFalse(m.hand.order or m.hand.confirmed)
            self.assertIsNone(m.own.pending)
            self.assertIsNone(m.role)
            state = frame("lead")
            m.observe(state)
            self.assertEqual(state["discarded"], ("6D", "6S", "7D", "7S"))
            self.assertEqual(state["opponent_known"], ("8H",))
            self.assertNotIn("replan", state)
            m.observe(frame("take", ("8H", None)))
            self.assertFalse(m.known)

    def test_new_deal_or_long_gap_discards_all_history(self):
        for boundary in (
            {"phase": "profile"},
            {"phase": "table", "action": "ready"},
            {"phase": "unknown", "action": "ready"},
            frame("lead", trump="D"),
            None,
        ):
            m = history()
            if boundary is None:
                for _ in range(3):
                    m.observe({"phase": "unknown"})
            else:
                m.observe(boundary)
            m.observe(frame("lead"))
            self.assertFalse(m.known or m.out)

    def test_gap_cannot_carry_history_across_connection_epoch(self):
        for blank_epoch in (0, 1):
            m = history()
            m.observe({"phase": "unknown"}, epoch=blank_epoch)
            m.observe(frame("lead"), epoch=1)
            self.assertFalse(m.out or m.known)

    def test_reconnect_discards_unconfirmed_pairs_and_pickups(self):
        m = history()
        m.observe(frame("done", ("9S", "TS")))
        m.observe(frame("take", ("JD", None)), epoch=1)
        self.assertEqual(m.out, {"6D", "6S", "7D", "7S"})
        self.assertFalse(m.known)
        m.observe(frame("pass", ("9H", None)), epoch=1)
        m.observe(frame("lead"), epoch=2)
        self.assertFalse(m.known)

    def test_wait_with_new_attack_does_not_erase_last_discard(self):
        m = TableMemory()
        m.observe(frame("done", ("6D", "7D")))
        m.observe(frame("wait", ("6S", None)))
        self.assertFalse(m.out)
        m.observe(frame("take", ("6S", None)))
        self.assertEqual(m.out, {"6D", "7D"})

    def test_wait_may_extend_bout_but_not_revive_a_pickup(self):
        m = TableMemory()
        m.observe(frame("take", ("6D", "7D"), ("6S", None)))
        m.observe(frame("wait", ("6D", "7D"), ("6S", "7S")))
        m.observe(frame("lead"))
        self.assertEqual(m.out, {"6D", "6S", "7D", "7S"})
        m.observe(frame("pass", ("9S", "TS"), ("9H", None)))
        m.observe(frame("wait", ("9S", "TS")))
        m.observe(frame("take", ("JD", None)))
        self.assertEqual(m.out, {"6D", "6S", "7D", "7S"})
        self.assertFalse(m.known)
