"""Balance reads and post-game transitions, without a network or a running phone."""

from unittest import TestCase
from unittest.mock import Mock, patch

import live
import live_phone as lp


def profile(n):
    return {"phase": "profile", "credits": n, "coins": 25}


LOBBY = {"phase": "open"}
READY = {"phase": "table", "action": "ready"}
TABS = [{"s": "Профиль", "x": 55, "y": 2177, "w": 145, "h": 30}]


class Balances(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        self.code = "DEVICE0001"
        self.seen = live.now() - lp.BALANCE_INTERVAL
        self.db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,seen,balance,coins,phase)
               VALUES(1,?,'…0001',1,1,?,4887,25,'profile')""",
            (live.identifier(self.code), self.seen),
        )
        self.db.refs[1] = self.code
        self.db.info["vs"] = live.now()
        self.port = lp.Port(self.db, 1, self.code)
        self.port.act = Mock()
        self.port.select = Mock()

    def frames(self, *games):
        self.port._capture = Mock(
            side_effect=[({"frame": i}, None, g.copy()) for i, g in enumerate(games)]
        )

    def test_idle_observation_repeats_once_per_minute_without_taps(self):
        self.db.sql("UPDATE phones SET enabled=0")
        stop = Mock()
        stop.is_set.side_effect = [False, False, False, True]
        self.port.read = Mock()
        self.port.tick = Mock()
        with (
            patch("live_phone.Port", return_value=self.port),
            patch("live_phone.now", side_effect=[1000, 1000, 1059, 1060, 1060]),
        ):
            lp.monitor(self.db, stop, 1, self.code)
        self.assertEqual(self.port.read.call_count, 2)
        self.port.tick.assert_not_called()
        self.port.act.assert_not_called()

    def test_changed_balance_requires_two_equal_captures(self):
        self.frames(profile(4722), profile(4723), profile(4723), profile(4723))
        self.assertEqual(self.port.read()[2]["phase"], "unconfirmed")
        p = self.db.phone(1)
        self.assertEqual((p["balance"], p["seen"]), (4887, self.seen))
        self.assertEqual(self.port.read()[0]["frame"], 3)
        p = self.db.phone(1)
        self.assertEqual((p["balance"], p["coins"], p["phase"]), (4723, 25, "profile"))
        self.assertGreater(p["seen"], self.seen)
        self.frames(profile(0), profile(0))
        self.port.read()
        self.assertEqual(self.db.phone(1)["balance"], 0)
        self.port.act.assert_not_called()

    def test_partial_or_malformed_reads_never_refresh_the_cache(self):
        self.db.set("farm", True)
        for g in [
            profile(None),
            profile(-1),
            profile(True),
            profile("5000"),
            {"phase": "profile", "credits": 7},
        ]:
            with self.subTest(g=g):
                self.frames(g)
                self.port.tick()
                p = self.db.phone(1)
                self.assertEqual(
                    (p["balance"], p["seen"], p["phase"]),
                    (4887, self.seen, "unconfirmed"),
                )
        self.port.act.assert_not_called()

    @patch("live_phone.vision.ocr", return_value=TABS)
    @patch("live_phone.vision.tab", return_value="open")
    def test_expired_balance_blocks_selection_and_only_opens_confirmed_tab(
        self, tab, ocr
    ):
        self.db.set("farm", True)
        self.frames(LOBBY, READY)
        self.port.tick()
        self.port.act.assert_not_called()
        self.frames(LOBBY, LOBBY)
        self.port.tick()
        self.port.act.assert_called_once_with({"frame": 1}, lp.PROFILE_TAB, "balance")
        self.port.select.assert_not_called()
        self.assertEqual(self.db.phone(1)["job"], "")

    def test_no_navigation_when_disabled_guarded_or_playing(self):
        self.frames(LOBBY)
        self.port.tick()
        self.db.set("farm", True)
        self.db.sql("UPDATE phones SET guard=1")
        self.frames(LOBBY)
        self.port.tick()
        self.db.sql(
            "UPDATE phones SET guard=0,job='farm',stake=100,started=?,baseline=4887",
            (live.now(),),
        )
        self.port.phase = "playing"
        self.port.play = Mock()
        self.frames(
            {"phase": "table", "action": "wait", "hand": ["8H"], "uncertain": False}
        )
        self.port.tick()
        self.port.play.assert_called_once()
        self.port.act.assert_not_called()
        self.port.select.assert_not_called()

    @patch("live_phone.vision.ocr", return_value=TABS)
    @patch("live_phone.vision.tab", return_value="open")
    def test_return_after_deal_ignores_rematch_and_records_verified_change_once(
        self, tab, ocr
    ):
        self.db.sql(
            "UPDATE phones SET job='farm',stake=100,started=?,baseline=4887",
            (live.now() - 60,),
        )
        self.port.phase = "playing"
        self.port.saw_hand = True
        self.frames(
            READY, READY, LOBBY, LOBBY, profile(4983), profile(4983), profile(4983)
        )
        self.port.tick()
        deadline = self.port.deadline
        self.port.tick()
        self.assertEqual(self.port.deadline, deadline)
        self.port.act.assert_called_once_with({"frame": 0}, lp.BACK, "farm")
        self.port.tick()
        self.port.act.assert_called_with({"frame": 3}, lp.PROFILE_TAB, "farm")
        self.port.tick()
        self.port.tick()
        self.assertEqual(self.db.phone(1)["job"], "")
        self.assertEqual(self.db.phone(1)["balance"], 4983)
        self.assertEqual([g["delta"] for g in self.db.sql("SELECT * FROM games")], [96])
        self.assertEqual(self.port.act.call_count, 2)
