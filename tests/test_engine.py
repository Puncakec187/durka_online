import csv
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from cards import beats, choose, duel
from engine import DEFAULTS, LOTS, Store, gross, price


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "test.db"
        self.store = Store(self.file)
        self.toggle("farming", False)
        self.toggle("running", True)

    def toggle(self, key, on):
        self.store.control(key, {"enabled": on})

    def issue(self, key="ABC101", amount=1000000, auto=True, buyer="Guest"):
        return self.store.create(amount, buyer, key, auto)

    def stage(self, oid):
        return self.store.thread(oid)["order"]

    def advance(self, n=1):
        for _ in range(n):
            self.store.tick()

    def test_paid_manual(self):
        oid = self.issue(auto=False)
        for i, (text, status) in enumerate(
            zip(
                ["Егор", "-", "Test_123", "+", "50 000", "-", "100000", "+"],
                ["confirm", "nick", "confirm", "balance", "verify", "balance", "verify", "queued"],
            )
        ):
            self.store.reply(oid, text, "answer" + str(i))
            self.store.reply(oid, text, "answer" + str(i))
            self.assertEqual(self.stage(oid)["status"], status)
        self.assertEqual(self.stage(oid)["nick"], "Test_123")
        self.advance(12)
        self.assertEqual(self.stage(oid)["delivered"], 1000000)
        self.assertEqual(self.stage(oid)["spent"], 1052632)
        stats = self.store.snapshot()["stats"]
        self.assertEqual((stats["closed"], stats["revenue"]), (1, 30000))

    def test_reject_bad_balance_and_no_side_effects(self):
        oid = self.issue(auto=False)
        self.store.reply(oid, "Test", "reply111")
        self.store.reply(oid, "+", "reply222")
        for val in ("-10", "1.2", "0", "2e30", "1000000001", "ку"):
            with self.assertRaises(ValueError):
                self.store.reply(oid, val, "reply333")
        self.assertEqual(self.stage(oid)["status"], "balance")
        self.store.reply(oid, "100000", "reply333")
        self.assertEqual(self.stage(oid)["status"], "verify")
        self.advance()
        self.assertEqual(self.stage(oid)["delivered"], 0)

    def test_parallel_replay(self):
        with ThreadPoolExecutor(5) as pool:
            result = set(pool.map(lambda _: self.issue(), range(20)))
        self.assertEqual(len(result), 1)
        self.advance(15)
        self.assertEqual(self.store.snapshot()["stats"]["total"], 1)
        with self.assertRaises(ValueError):
            self.issue(amount=10000)
        self.issue()
        self.assertEqual(self.store.snapshot()["stats"]["sent"], 1000000)

    def test_fair_queue_guard(self):
        a = self.issue(amount=500000)
        b = self.issue(key="ABC102", amount=200000)
        c = self.issue(key="ABC103", amount=200000, buyer="Другой")
        self.advance()
        self.assertEqual(self.stage(b)["status"], "queued")
        self.assertNotEqual(self.stage(a)["device"], self.stage(c)["device"])
        self.assertEqual(self.stage(c)["status"], "sending")
        self.advance(8)
        self.assertEqual(self.store.snapshot()["stats"]["closed"], 3)

    def test_interrupt_resume(self):
        oid = self.issue()
        self.advance()
        done = self.stage(oid)["delivered"]
        self.assertGreater(done, 0)
        self.store.control("cancel", {"id": oid})
        self.assertEqual(self.stage(oid)["status"], "review")
        self.advance(3)
        self.assertEqual(self.stage(oid)["delivered"], done)
        with self.assertRaises(ValueError):
            self.store.control("reconcile", {"id": oid, "delivered": 0, "resume": True})
        self.store.control("reconcile", {"id": oid, "delivered": done, "resume": True})
        self.store = Store(self.file)
        self.advance()
        self.assertEqual(self.stage(oid)["delivered"], done)
        self.toggle("running", True)
        self.advance(10)
        self.assertEqual(self.stage(oid)["spent"], gross(1000000, 5))
        self.assertEqual(
            self.store.snapshot()["devices"][0]["balance"], 1800000 - gross(1000000, 5)
        )

    def test_partial_closed(self):
        oid = self.issue()
        self.advance()
        self.store.control("cancel", {"id": oid})
        n = self.stage(oid)["delivered"]
        self.store.control("reconcile", {"id": oid, "delivered": n, "resume": False})
        self.advance(2)
        self.assertEqual(self.stage(oid)["status"], "cancelled")
        self.assertEqual(self.store.snapshot()["stats"]["revenue"], 0)
        self.assertEqual(self.store.snapshot()["stats"]["sent"], n)

    def test_pause_no_debit(self):
        oid = self.issue()
        self.advance()
        self.toggle("delivery", False)
        self.toggle("farming", True)
        before = self.store.snapshot()["devices"][0]
        self.advance(2)
        self.assertEqual(self.store.snapshot()["devices"][0], before)
        self.assertEqual(self.store.snapshot()["devices"][1]["games"], 2)
        with self.assertRaises(ValueError):
            self.store.control("device", {"id": self.stage(oid)["device"], "enabled": False})

    def test_reserve_and_funds(self):
        self.store.control("settings", dict(DEFAULTS, reserve=1800000, lots=list(LOTS)))
        self.toggle("farming", True)
        oid = self.issue()
        self.advance()
        self.assertEqual(self.stage(oid)["status"], "queued")
        self.assertEqual(sum(r["games"] for r in self.store.snapshot()["devices"]), 0)
        self.toggle("farming", False)
        for _ in range(2):
            self.store.control("topup", {"id": 1, "key": "test1234", "amount": gross(1000000, 5)})
        self.advance(8)
        self.assertEqual(self.store.snapshot()["devices"][0]["balance"], 1800000)
        self.assertEqual(self.store.snapshot()["devices"][0]["delta"], 0)
        self.assertEqual(self.stage(oid)["status"], "done")

    def test_limits_frozen(self):
        oid = self.issue(amount=25000)
        self.store.control("settings", dict(DEFAULTS, rate=50000, fee=15, lots=[10000]))
        with self.assertRaises(ValueError):
            self.issue(key="ABC202", amount=25000)
        self.advance()
        self.assertEqual(self.stage(oid)["price"], 750)
        self.assertEqual(self.stage(oid)["spent"], gross(25000, 5))
        self.assertEqual(price(30050, 10000), 301)

    def test_concurrent_controls(self):
        oid = self.issue()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: self.store.tick(), range(10)))
        self.assertEqual(self.stage(oid)["spent"], 1052632)
        self.assertEqual(self.store.snapshot()["stats"]["sent"], 1000000)

    def test_rollback_on_error(self):
        self.toggle("farming", True)
        oid = self.issue()
        with (
            patch("engine.duel", side_effect=RuntimeError("test")),
            self.assertRaises(RuntimeError),
        ):
            self.advance()
        self.assertEqual(self.stage(oid)["status"], "queued")
        self.assertEqual(self.store.snapshot()["devices"][0]["balance"], 1800000)

    def test_csv_utf8(self):
        self.issue()
        with self.assertRaises(ValueError):
            self.issue(key="EXCEL12", buyer="=2+2")
        report = list(
            csv.reader(io.StringIO(self.store.export().decode("utf-8-sig")), delimiter=";")
        )
        self.assertEqual(len(report), 2)
        self.assertEqual(report[1][0], "D-ABC101")

    def test_fee_boundary(self):
        for fee in (0, 1, 5, 39, 40):
            for amount in (1, 98, 101, *LOTS):
                cost = gross(amount, fee)
                self.assertEqual(cost * (100 - fee) // 100, amount)
                self.assertLess((cost - 1) * (100 - fee) // 100, amount)


class CardRules(unittest.TestCase):
    def test_beating(self):
        self.assertTrue(beats("6S", "AD", "S"))
        self.assertFalse(beats("AC", "6D", "S"))
        self.assertFalse(beats("6S", "7S", "S"))
        self.assertEqual(choose(["7D", "AS", "8D"], "S", target="6D"), "7D")
        self.assertIsNone(choose(["7S"], "S", table=["7D", "8D"]))
        self.assertEqual(choose(["6C", "8D"], "S", table=["7H", "8H"]), "8D")

    def test_seeded_duels(self):
        results = [duel(i) for i in range(100)]
        self.assertEqual(results, [duel(i) for i in range(100)])
        self.assertIn(-1, results)
        self.assertIn(1, results)
        self.assertTrue(set(results) <= {-1, 0, 1})
