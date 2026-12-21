"""Settlement of an unreadable deal without a real device or a new stake."""
import time
from unittest import TestCase

import live
import live_phone as lp
import test_farm_create as farm


class UnseenDeal(TestCase):
    def setUp(self):
        w = self.w = farm.FarmCreate()
        self.addCleanup(w.doCleanups)
        w.setUp()
        self.db, self.port = w.db, w.port
        w.tick(farm.setup(), farm.setup())
        w.tick(farm.ready())
        self.db.sql("UPDATE phones SET started=started-60")
        self.port.match = None
        w.tick((None, dict(farm.DEAL[1], hand=["??"], trump="?", uncertain=True)))
        self.assertFalse(self.port.saw_hand)

    def test_rematch_and_lobby_do_not_replay_stake(self):
        w = self.w
        w.tick(farm.ready())
        self.assertEqual(self.port.phase, "link_check")
        w.tick(farm.ready())
        w.tick(farm.lobby(), farm.lobby())
        w.tick(farm.lobby())
        self.assertEqual(w.taps(), [lp.CREATE_TABLE, lp.READY, lp.PROFILE_TAB])
        w.tick(farm.profile(4583), farm.profile())
        self.assertTrue(self.db.phone(1)["job"])
        w.tick(farm.profile(4583), farm.profile(4583))
        self.assertFalse(self.db.phone(1)["guard"])
        w.tick(farm.profile(4583))
        w.tick(farm.setup(), farm.setup())
        self.assertEqual(w.taps()[-2:], [lp.SETUP_TAB, lp.CREATE_TABLE])
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])

    def test_direct_profile_delayed_win_honours_pause(self):
        self.db.set("farm", False)
        w = self.w
        for _ in range(2):
            w.tick(farm.profile(), farm.profile())
        self.assertTrue(self.db.phone(1)["job"])
        w.tick(farm.profile(4779), farm.profile(4779))
        w.tick(farm.profile(4779))
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": 96}])
        self.assertEqual(w.taps(), [lp.CREATE_TABLE, lp.READY])

    def test_timeout_unknown_is_archived_once(self):
        self.port.deadline = live.now() - 1
        self.w.tick(farm.lobby(), farm.lobby())
        self.w.tick(farm.profile(), farm.profile())
        self.port._check_balance = (0, time.monotonic() - 6)
        self.w.tick(farm.profile(), farm.profile())
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.sql("SELECT * FROM games"))
        self.assertEqual(self.db.sql("SELECT reason FROM farm_reviews"),
                         [{"reason": live.RECHECK_TIMEOUT}])

    def test_impossible_change_does_not_release_stake(self):
        self.w.tick(farm.ready())
        self.w.tick(farm.profile(4100), farm.profile(4100))
        self.port._check_balance = (-583, time.monotonic() - 16)
        with self.assertRaises(lp.Check):
            self.w.tick(farm.profile(4100), farm.profile(4100))
        self.assertTrue(self.db.phone(1)["job"])
        self.assertFalse(self.db.sql("SELECT * FROM games"))
