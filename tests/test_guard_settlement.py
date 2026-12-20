"""Reconcile an interrupted farm before guarded reset, with no device I/O."""

from unittest import TestCase
from unittest.mock import patch

from test_live import paid

import live
import live_ui


class GuardSettlement(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        clock = patch("live.now", return_value=2000)
        clock.start()
        self.addCleanup(clock.stop)
        self.db.sql(
            """INSERT INTO phones(id,key,online,enabled,guard,job,started,stake,
               baseline,phase,balance,seen) VALUES(1,'local',1,1,1,'farm',1750,
               100,4000,'profile',3900,1990)"""
        )
        self.token = self.db.reset_token(self.db.phone(1))

    def test_loss_once_even_on_stale_confirmation(self):
        ui = live_ui.Panel(self.db)
        _, keys, _ = ui.change("reset.1")
        ui.change(keys[0][0]["callback_data"].split(":")[-1])
        self.assertEqual(
            self.db.one("SELECT delta,seconds FROM games"),
            {"delta": -100, "seconds": 240},
        )
        self.assertFalse(self.db.phone(1)["enabled"])
        self.assertIsNone(self.db.phone(1)["started"])
        with self.assertRaises(ValueError):
            self.db.reset_guard(1, self.token)
        self.assertEqual(self.db.stats(0)["games"], 1)

    def test_win(self):
        self.db.sql("UPDATE phones SET balance=4096")
        self.db.reset_guard(1, self.token)
        self.assertEqual(self.db.stats(0)["won"], 96)

    def test_doubtful_balance_retained_for_review(self):
        for change in (
            "online=0",
            "phase='table'",
            "seen=1750",
            "seen=1880",
            "seen=2001",
            "balance=3999",
            "balance=4000",
            "balance=NULL",
        ):
            with self.subTest(change=change):
                self.db.sql(
                    "UPDATE phones SET online=1,guard=1,enabled=1,job='farm',started=1750,stake=100,baseline=4000,phase='profile',balance=3900,seen=1990"
                )
                self.db.sql("UPDATE phones SET " + change)
                self.db.reset_guard(1, self.token)
                self.assertFalse(self.db.phone(1)["guard"])
                self.assertEqual(self.db.stats(0)["games"], 0)
                self.assertEqual(
                    self.db.one("SELECT baseline,started FROM farm_reviews"),
                    {"baseline": 4000, "started": 1750},
                )
                self.db.sql("DELETE FROM farm_reviews")

    def test_do_not_touch_replacement_trial_delivery_or_active_phone(self):
        for change in (
            "started=1751",
            "guard=0",
            "enabled=0",
            "oid='abc'",
            "job='delivery'",
        ):
            with self.subTest(change=change):
                self.db.sql(
                    "UPDATE phones SET job='farm',oid='',enabled=1,guard=1,started=1750"
                )
                self.db.sql("UPDATE phones SET " + change)
                before = self.db.phone(1)
                with self.assertRaises(ValueError):
                    self.db.reset_guard(1, self.token)
                self.assertEqual(self.db.phone(1), before)
                self.assertEqual(self.db.stats(0)["games"], 0)

    def test_refund_during_started_delivery_can_be_released_without_credit(self):
        self.db.ingest([paid()])
        self.db.update_order("A123", phone=1, stage="play")
        self.db.sql("UPDATE phones SET job='delivery',oid='A123' WHERE id=1")
        self.assertFalse(self.db.reset_token(self.db.phone(1)))
        self.db.ingest([paid(state="refund")])
        token = self.db.reset_token(self.db.phone(1))
        self.assertTrue(token)
        self.db.reset_guard(1, token)
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.phone(1)["enabled"])
        self.assertEqual(self.db.order("A123")["verified"], 0)
        self.assertEqual(self.db.stats(0)["games"], 0)

    def test_failed_release_rolls_back_settlement(self):
        self.db.sql(
            "CREATE TRIGGER refusal BEFORE UPDATE ON phones BEGIN SELECT RAISE(FAIL,'busy'); END"
        )
        with self.assertRaises(live.sqlite3.IntegrityError):
            self.db.reset_guard(1, self.token)
        self.assertEqual(self.db.stats(0)["games"], 0)
        self.assertEqual(self.db.phone(1)["started"], 1750)
