import json
import tempfile
import threading
import time
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import live
import live_phone
import live_ui
import phone_setup as setup
import services
import vsphone

PAD = "TESTPHONE1234"
KEY = live.identifier(PAD)
PKG = services.DURAK_PACKAGE
PROFILE = {"phase": "profile", "credits": 3719, "coins": 9}


class Onboarding(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "live.db"
        self.db = live.Live(self.file)
        self.addCleanup(self.db.db.close)
        self.db.sql(
            "INSERT INTO phones(id,key,suffix,online) VALUES(7,?,'…1234',1)", (KEY,)
        )
        self.db.sql(
            "INSERT INTO phones(id,key,suffix,online,enabled,balance) VALUES(1,?,'…ABCD',1,1,123)",
            (live.identifier("OLDPHONEABCD"),),
        )
        self.db.refs = {7: PAD, 1: "OLDPHONEABCD"}
        self.db.info.update(vs=live.now())
        self.port = live_phone.Port(self.db, 7, PAD)
        self.port.stop = threading.Event()
        self.db.ports[7] = self.port
        self.ui = live_ui.Panel(self.db)
        self.commands = []
        self.game = {"phase": "unknown"}
        self.apps = [{"packageName": "com.android.vending"}]
        self.recognize = Mock(return_value=("unknown", None))
        self.port.control.request = self.request
        self.port.control.frame = Mock(side_effect=self.frame)
        self.result = 3
        self.after_command = None
        for mock in (
            patch("play_screen.recognize", self.recognize),
            patch("vsphone.wait_for_frame"),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def request(self, op, params):
        if op == "listInstalledApp":
            self.assertEqual(params, {"padCodes": [PAD]})
            return [{"padCode": PAD, "apps": self.apps}]
        if op == "padTaskDetail":
            return [
                {"padCode": PAD, "taskId": n, "taskStatus": self.result}
                for n in params["taskIds"]
            ]
        self.commands.append((op, params))
        self.assertEqual(params["padCodes"], [PAD])
        if self.after_command:
            self.after_command()
        return [{"padCode": PAD, "taskId": len(self.commands), "vmStatus": 1}]

    def frame(self, s, *, local):
        self.assertTrue(local)
        self.assertEqual(s["code"], PAD)
        s["frame"] = ("test", 1080, 2220, time.monotonic())
        return {
            "frame": "test",
            "width": 1080,
            "height": 2220,
            "game": self.game,
            "image": Image.new("RGB", (1080, 2220)),
        }

    def start(self):
        self.assertEqual(setup.start(self.db, 7, KEY), "")
        self.assertEqual(self.db.phone(7)["job"], "onboard")

    def ticks(self, n=1):
        for _ in range(n):
            self.port.control.last_action = -10
            setup.tick(self.port)

    def test_from_telegram_to_install_login_and_two_profile_reads(self):
        self.assertIn("Настроить новый телефон", str(self.ui.change("phones")))
        self.assertIn(
            "…1234",
            self.ui.change("newphones")[0] + str(self.ui.render("newphones")[1]),
        )
        self.assertNotIn("…ABCD", str(self.ui.render("newphones")))
        view = self.ui.change("onboard.7")
        self.assertIn("Google Play", view[0])
        self.assertFalse(self.db.phone(7)["job"])
        yes = view[1][0][0]["callback_data"].split(":", 2)[2]
        watched = self.ui.change(yes)
        self.assertIn("1/4", watched[0])
        self.assertNotIn("device.", str(watched))
        self.ui.deliver = Mock()
        self.ui.show(watched, {"message_id": 19})
        self.ticks()
        self.ui.finish_refresh()
        self.assertIn("2/4", self.ui.deliver.call_args.args[0][0])
        self.assertEqual(self.ui.deliver.call_args.args[1], {"message_id": 19})
        self.assertEqual(self.commands, [("durakPlayPage", {"padCodes": [PAD]})])
        self.recognize.return_value = ("install", (540, 755))
        self.ticks()
        self.assertEqual(len(self.commands), 1)
        self.ticks(2)
        self.assertEqual(self.commands[-1][1]["positions"][0]["y"], 755)
        self.apps.append({"packageName": PKG, "appState": 1})
        self.ticks()
        self.assertEqual(len(self.commands), 2)
        self.apps[-1]["appState"] = 0
        self.ticks()
        self.assertEqual(self.commands[-1][1]["pkgName"], PKG)
        self.recognize.return_value = ("google", (490, 1380))
        self.ticks(3)
        self.assertEqual(self.commands[-1][1]["positions"][0]["y"], 1380)
        self.assertEqual(
            [cmd for cmd, _ in self.commands],
            ["durakPlayPage", "simulateTouch", "startApp", "simulateTouch"],
        )
        self.game = PROFILE
        self.ticks()
        self.assertIsNone(self.db.phone(7)["balance"])
        self.game = dict(PROFILE, credits=3699)
        self.ticks()
        self.assertIsNone(self.db.phone(7)["balance"])
        self.ticks()
        self.ui.finish_refresh()
        self.assertIsNone(self.ui.setup_panel)
        self.assertIsNone(setup.view(self.db, 7))
        p = self.db.phone(7)
        self.assertEqual(
            (p["job"], p["phase"], p["coins"], p["balance"], p["enabled"]),
            ("", "profile", 9, 3699, 0),
        )
        self.assertFalse(self.db.config()["farm"])
        self.assertEqual(self.db.phone(1)["balance"], 123)
        self.assertEqual(setup.candidates(self.db), [])

    def test_login_holds_screen_and_survives_restart(self):
        self.start()
        self.ticks()
        self.recognize.return_value = ("manual", None)
        self.ticks()
        token, text, paused = setup.view(self.db, 7)
        self.assertTrue(paused)
        self.assertIn("VSPhone", text)
        self.assertIn("Продолжить", str(self.ui.render("phone.7")))
        count = self.port.control.frame.call_count
        self.ticks(5)
        self.assertIn("Google Play", live_phone.inspect_phone(self.db, 7))
        self.assertEqual(self.port.control.frame.call_count, count)
        other = live.Live(self.file)
        self.addCleanup(other.db.close)
        self.assertTrue(setup.view(other, 7)[2])
        self.assertTrue(setup.resume(other, 7, token))
        self.assertEqual(other.phone(7)["guard"], 0)
        self.assertEqual(setup.cancel(other, 7, setup.view(other, 7)[0]), "")
        self.assertEqual(other.phone(7)["job"], "")

    def test_preinstalled_game_resume_opens_profile_once(self):
        self.apps.append({"packageName": PKG})
        self.start()
        self.ticks()
        self.recognize.return_value = ("manual", None)
        self.ticks()
        token, _, paused = setup.view(self.db, 7)
        self.assertTrue(paused)
        self.ui.change("resume.7." + token)
        self.assertTrue(setup.cancel(self.db, 7, token))
        self.game = {"phase": "open"}
        with patch(
            "live_turns.ocr",
            return_value=[{"s": "Профиль", "x": 40, "y": 2145, "w": 90, "h": 54}],
        ):
            self.ticks(4)
        self.assertEqual([op for op, _ in self.commands], ["startApp", "simulateTouch"])
        pos = self.commands[-1][1]["positions"][0]
        self.assertEqual((pos["x"], pos["y"]), live_phone.PROFILE_TAB)
        self.game = PROFILE
        self.ticks(2)
        self.assertEqual(self.db.phone(7)["balance"], 3719)

    def test_reservation_excludes_used_or_busy_phones_and_blocks_farm(self):
        self.assertTrue(setup.start(self.db, 1, live.identifier("OLDPHONEABCD")))
        self.assertTrue(setup.start(self.db, 7, "wrong"))
        self.db.sql("INSERT INTO orders(oid,state,phone) VALUES('ORDER','paid',7)")
        self.assertTrue(setup.start(self.db, 7, KEY))
        self.db.sql("DELETE FROM orders")
        for field in (
            "guard",
            "enabled",
            "stake",
            "started",
            "baseline",
            "nick",
            "balance",
            "job",
        ):
            old = self.db.phone(7)[field]
            self.db.sql(f"UPDATE phones SET {field}=1 WHERE id=7")
            self.assertTrue(setup.start(self.db, 7, KEY), field)
            self.db.sql(f"UPDATE phones SET {field}=? WHERE id=7", (old,))
        self.start()
        self.ui.change("device.7")
        self.assertFalse(self.db.phone(7)["enabled"])
        self.assertTrue(setup.start(self.db, 7, KEY))
        with self.assertRaises(ValueError):
            self.db.manual_action(Mock(), {})
        self.ui.off()
        self.assertTrue(setup.view(self.db, 7)[2])
        self.assertFalse(self.db.phone(7)["guard"])
        self.ticks()
        self.assertFalse(self.commands)

    def test_unknown_stale_or_cancelled_screen_gets_no_tap(self):
        self.start()
        self.ticks()
        self.recognize.side_effect = [
            ("install", (540, 744)),
            ("install", (540, 784)),
            ("unknown", None),
        ]
        self.ticks(3)
        self.assertEqual(len(self.commands), 1)
        self.db.refs[7] = "NEWPHONE1234"
        self.ticks()
        self.assertEqual(len(self.commands), 1)
        self.db.refs[7] = PAD
        token = setup.view(self.db, 7)[0]
        self.recognize.side_effect = lambda *a: (
            setup.cancel(self.db, 7, token),
            ("install", (540, 784)),
        )[1]
        self.ticks(2)
        self.assertFalse(self.db.phone(7)["job"])
        self.assertEqual(len(self.commands), 1)

    def test_unconfirmed_install_never_repeated(self):
        self.start()
        self.ticks()
        self.recognize.return_value = ("install", (550, 722))

        def lost():
            raise services.TemporaryError("PRIVATE-UPSTREAM-DETAILS")

        self.after_command = lost
        self.ticks(7)
        self.assertEqual(len(self.commands), 2)
        self.assertTrue(setup.view(self.db, 7)[2])
        self.assertNotIn(
            "PRIVATE-UPSTREAM",
            str(self.db.sql("SELECT * FROM logs")) + str(self.ui.render("phone.7")),
        )

    def test_wait_for_pending_command_and_connection(self):
        self.start()
        self.ticks()
        self.result = 2
        self.ticks(3)
        self.assertEqual(self.port.control.frame.call_count, 1)
        self.result = 3
        self.db.info["vs_error"] = "offline"
        self.ticks()
        self.assertIn("Нет связи", setup.view(self.db, 7)[1])
        self.db.info["vs_error"] = ""
        self.ticks()
        self.assertEqual(self.port.control.frame.call_count, 2)
        self.assertEqual(len(self.commands), 1)

    def test_wrong_resolution_never_launches_apps(self):
        self.start()
        self.port.control.frame.side_effect = vsphone.UnsupportedScreen()
        self.ticks(2)
        self.assertIn("вертикально", setup.view(self.db, 7)[1])
        self.assertFalse(self.commands)

    def test_profile_timeout_and_read_only_recovery(self):
        self.apps.append({"packageName": PKG})
        self.start()
        self.game = {"phase": "profile"}
        self.ticks(2)
        self.db.setups[7].since -= 45
        self.ticks()
        token, message, waiting = setup.view(self.db, 7)
        self.assertTrue(waiting)
        self.assertEqual(message, setup.PROFILE_TIMEOUT)
        self.assertIsNone(self.db.phone(7)["balance"])
        self.assertFalse(setup.resume(self.db, 7, token))
        self.game = PROFILE
        self.ticks()
        self.assertIsNone(self.db.phone(7)["balance"])
        self.ticks()
        self.assertEqual(self.db.phone(7)["balance"], PROFILE["credits"])
        self.assertFalse(self.db.phone(7)["job"])
        self.assertFalse(self.db.phone(7)["enabled"])
        self.assertFalse(self.commands)

    @patch("services.tg_call")
    def test_old_progress_refresh_reopens_completed_phone_read_only(self, tg):
        self.ui.bot, self.ui.owner, self.ui.session = "999", "42", "abcddcba"
        self.ui.update(
            {
                "callback_query": {
                    "id": "a",
                    "from": {"id": 42},
                    "data": "tf4:1234abcd:phone.7",
                    "message": {
                        "from": {"id": 999},
                        "chat": {"id": 42, "type": "private"},
                        "message_id": 19,
                    },
                }
            }
        )
        self.assertEqual(tg.call_args.args[0], "editMessageText")
        self.assertIn("…1234", tg.call_args.args[1]["text"])
        self.assertFalse(self.commands)

    @patch("services.tg_call")
    def test_pre_restart_continue_only_refreshes_card_then_fresh_button_installs(
        self, tg
    ):
        self.start()
        setup.pause_all(self.db)
        self.ui.bot, self.ui.owner, self.ui.session = "999", "42", "abcddcba"

        def press(data):
            self.ui.update(
                {
                    "callback_query": {
                        "id": "a",
                        "from": {"id": 42},
                        "data": data,
                        "message": {
                            "from": {"id": 999},
                            "chat": {"id": 42, "type": "private"},
                            "message_id": 19,
                        },
                    }
                }
            )

        press("tf4:1234abcd:resume.7.1234567890ab")
        self.assertTrue(setup.view(self.db, 7)[2])
        self.ticks()
        self.assertFalse(self.commands)
        params = tg.call_args.args[1]
        self.assertEqual(params["message_id"], 19)
        fresh = params["reply_markup"]["inline_keyboard"][0][0]["callback_data"]
        self.assertTrue(fresh.startswith("tf4:abcddcba:resume.7."))
        press(fresh)
        self.recognize.return_value = ("install", (540, 1715))
        self.ticks()
        self.assertFalse(self.commands)
        self.ticks()
        self.assertEqual([op for op, _ in self.commands], ["simulateTouch"])
        self.assertEqual(self.commands[0][1]["positions"][0]["y"], 1715)

    def test_listing_timeout_explains_what_was_not_detected(self):
        self.start()
        self.ticks(2)
        self.db.setups[7].since -= 45
        self.ticks()
        _, message, waiting = setup.view(self.db, 7)
        self.assertTrue(waiting)
        self.assertIn("кнопку «Установить»", message)
        self.assertEqual(len(self.commands), 1)

    def test_isolated_manual_control_and_telegram_retries(self):
        self.start()
        other = Mock(
            devices={"onboarding": {"code": PAD}, "old": {"code": "OLDPHONEABCD"}}
        )
        with self.assertRaises(ValueError):
            self.db.manual_action(other, {"ref": "onboarding"})
        self.db.manual_action(other, {"ref": "old"})
        other.handle.assert_called_once_with("action", {"ref": "old"})
        self.ui.deliver = Mock(side_effect=[None, services.TemporaryError(), None])
        self.ui.show(self.ui.render("phone.7"), {"message_id": 12})
        self.ticks()
        self.ui.finish_refresh()
        self.ui.finish_refresh()
        self.assertEqual(self.ui.deliver.call_count, 3)
        self.assertIn("2/4", self.ui.deliver.call_args.args[0][0])

    def test_resume_from_verified_listing_and_play_confirm(self):
        self.start()
        self.ticks()
        self.recognize.return_value = ("manual", None)
        self.ticks()
        token = setup.view(self.db, 7)[0]
        self.assertEqual(setup.resume(self.db, 7, token), "")
        self.recognize.return_value = ("install", (540, 640))
        self.ticks(2)
        self.assertEqual(
            [op for op, _ in self.commands], ["durakPlayPage", "simulateTouch"]
        )
        self.recognize.return_value = ("manual", None)
        self.ticks(2)
        self.assertTrue(setup.view(self.db, 7)[2])
        self.assertEqual(len(self.commands), 2)

    def test_cancel_pending_then_wait_before_restart(self):
        self.start()
        self.ticks()
        self.assertEqual(setup.cancel(self.db, 7, setup.view(self.db, 7)[0]), "")
        self.start()
        self.result = 2
        self.ticks()
        self.assertEqual(len(self.commands), 1)
        self.result = 3
        self.apps.append({"packageName": PKG, "appState": 2})
        self.ticks(2)
        self.assertEqual(len(self.commands), 1)
        self.apps[-1]["appState"] = 0
        self.game = {"phase": "private"}
        self.ticks()
        self.assertEqual(self.commands[-1][0], "startApp")

    def test_manual_login_reserves_monitor_while_global_farm_runs(self):
        self.start()
        self.db.set("farm", True)
        setup.pause_all(self.db)
        stop = Mock()
        stop.is_set.side_effect = [False, True, True]
        with (
            patch.object(self.port, "read") as read,
            patch.object(self.port, "tick") as tick,
        ):
            live_phone._poll_phone(self.db, stop, 7, PAD, self.port)
        tick.assert_not_called()
        read.assert_not_called()
        self.port.control.frame.assert_not_called()
        self.assertFalse(self.commands)

    @patch.dict(services.KEYS, VSPHONE_KEY="ak", VSPHONE_SECRET="sk")
    @patch("services.fetch", return_value='{"code":200,"data":[]}')
    def test_limited_intent_not_arbitrary_commands(self, fetch):
        for bad in ([PAD, PAD], ["?"], None, PAD):
            with self.assertRaises(services.ExternalError):
                services.vs_request("durakPlayPage", {"padCodes": bad})
        for path in ("asyncCmd", "durakPlayPage"):
            with self.assertRaises(services.ExternalError):
                services.vs_request(
                    path, {"padCodes": [PAD], "scriptContent": "user text"}
                )
        fetch.assert_not_called()
        services.vs_request("durakPlayPage", {"padCodes": [PAD]})
        url, _, body = fetch.call_args.args
        self.assertTrue(url.endswith("/asyncCmd"))
        self.assertEqual(
            json.loads(body),
            {
                "padCodes": [PAD],
                "scriptContent": "am start -a android.intent.action.VIEW -d market://details?id=com.rstgames.durak -p com.android.vending",
            },
        )
