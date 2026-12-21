"""Regression checks for the three-phone outage and the closed-table alert."""

import threading
import time
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

import farm_dialog
import live
import live_phone as lp
import live_ui
import services
import test_farm_create as farm
import test_twin_recovery as twin
import vsphone


def notice(message="Игра была удалена или закончена", button="ОК"):
    image = Image.new("RGB", (1080, 2220), (12, 30, 40))
    image.paste("white", (72, 924, 1000, 1290))
    image.paste((0, 130, 130), (842, 1172, 894, 1210))
    image.info["words"] = [
        dict(s=message, x=140, y=182, w=762, h=45),
        dict(s=button, x=842, y=346, w=52, h=38),
    ]
    return image, {"phase": "unknown"}


class ClosedTable(TestCase):
    def setUp(self):
        w = self.w = farm.FarmCreate()
        self.addCleanup(w.doCleanups)
        w.setUp()
        self.db = w.db
        self.port = w.port

    def test_notice_after_create_rechecks_profile_and_restarts(self):
        w = self.w
        w.tick(farm.setup(), farm.setup())
        w.tick(notice())
        self.assertEqual(w.taps(), [lp.CREATE_TABLE])
        w.tick(notice(button="OK"))
        self.assertEqual(w.taps(), [lp.CREATE_TABLE, (868, 1191)])
        self.assertEqual(self.port.control.action.call_args.args[1]["frame"], 4)
        w.tick(notice())
        w.tick(farm.lobby(), farm.lobby())
        self.assertEqual(w.taps()[-1], lp.PROFILE_TAB)
        w.tick(farm.profile(), farm.profile())
        self.assertFalse(self.db.phone(1)["job"])
        self.assertFalse(self.db.sql("SELECT * FROM games"))
        self.assertTrue(self.db.config()["farm"])
        self.port.retry_after = 0
        w.tick(farm.profile())
        w.tick(farm.setup(), farm.setup())
        self.assertEqual(w.taps().count(lp.CREATE_TABLE), 2)
        self.assertEqual(w.taps().count((868, 1191)), 1)

    def test_dealt_game_receipt_loss_does_not_duplicate_ok_or_game(self):
        w = self.w
        w.tick(farm.setup(), farm.setup())
        w.tick(farm.ready())
        w.tick(farm.DEAL)
        w.tick(notice())
        self.port.control.action.side_effect = services.TemporaryError("PRIVATE")
        w.tick(notice())
        self.port.control.action.side_effect = None
        w.tick(notice())
        w.tick(farm.lobby(), farm.lobby())
        w.tick(farm.profile(4583), farm.profile(4583))
        self.assertEqual(w.taps().count((868, 1191)), 1)
        self.assertEqual(w.taps()[-1], lp.PROFILE_TAB)
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])
        self.assertFalse(self.db.phone(1)["guard"])

    def test_other_dialog_or_changed_frame_cannot_tap(self):
        w = self.w
        for modal in (notice("Вы уверены?"), notice(button="Да"), notice("Игра была удалена")):
            w.tick(modal)
            w.tick(modal)
        w.tick(notice())
        w.tick(notice("Сдаться?"))
        w.tick(notice())
        self.db.set("farm", False)
        w.tick(notice())
        self.assertEqual(w.taps(), [])

    def test_no_ok_on_same_receipt_changed_owner_or_pending_command(self):
        w = self.w
        w.tick(notice())
        w.seq -= 1
        w.tick(notice())
        self.db.sql("UPDATE phones SET changed=changed+1")
        w.tick(notice())
        self.port.s["task"] = ({3}, time.monotonic())
        w.tick(notice())
        self.assertEqual(w.taps(), [])

    def test_missing_ink_or_extra_button_is_not_the_notice(self):
        image, _ = notice()
        words = image.info["words"]
        self.assertTrue(farm_dialog.possible(image))
        self.assertIsNone(farm_dialog.closed_table_ok(image, lambda _: words + [words[-1]]))
        image.paste("white", (842, 1172, 894, 1210))
        self.assertIsNone(farm_dialog.closed_table_ok(image, lambda _: words))

    def test_notice_after_ready_payout_during_disconnect_goes_to_recheck(self):
        w = self.w
        w.tick(farm.setup(), farm.setup())
        w.tick(farm.ready())
        self.db.sql("UPDATE phones SET started=started-1")
        self.port.match = None
        w.tick(notice())
        w.tick(notice())
        w.tick(farm.lobby(), farm.lobby())
        w.tick(farm.profile(4583), farm.profile(4583))
        self.assertEqual(self.port.phase, "link_check")
        w.tick(farm.profile(4583), farm.profile(4583))
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": -100}])

    def test_ocr_reset_discards_previous_candidate(self):
        w = self.w
        w.tick(notice())
        with patch("live_turns.ocr", side_effect=ValueError("Недоступен Windows OCR")):
            w.tick(notice())
        self.port._setup_retry_at = 0
        w.tick(notice())
        self.assertEqual(w.taps(), [])
        w.tick(notice())
        self.assertEqual(w.taps(), [(868, 1191)])

    def guard(self):
        self.db.sql(
            """UPDATE phones SET guard=1, job='farm', baseline=4683, stake=100,
               started=?, status=?, phase='open'""", (live.now()-120, live.LINK_STOP)
        )

    def test_legacy_requires_farm_enabled_then_only_profile_then_settlement(self):
        self.guard()
        self.db.set("farm", False)
        self.port.resume_old_link()
        self.assertEqual(self.db.phone(1)["guard"], 1)
        ui = live_ui.Panel(self.db)
        _, keys, _ = ui.change("switch.farm")
        ui.change(keys[0][0]["callback_data"].split(":")[-1])
        self.assertTrue(self.db.config()["farm"])
        self.port.resume_old_link()
        self.assertEqual(self.port.phase, "link_check")
        w = self.w
        w.tick(farm.ready())
        w.tick(farm.DEAL)
        w.tick(farm.lobby(), farm.lobby())
        self.assertEqual(w.taps(), [lp.PROFILE_TAB])
        w.tick(farm.profile(4779), farm.profile(4778))
        self.assertFalse(self.db.sql("SELECT * FROM games"))
        w.tick(farm.profile(4779), farm.profile(4779))
        self.assertEqual(self.db.sql("SELECT delta FROM games"), [{"delta": 96}])
        self.assertEqual(self.db.phone(1)["job"], "")
        w.tick(farm.profile(4779))
        self.assertEqual(w.taps(), [lp.PROFILE_TAB, lp.SETUP_TAB])

    def test_old_balance_saved_separately_and_no_manual_guard_release(self):
        self.guard()
        self.db.sql("UPDATE phones SET status='Ручная остановка'")
        self.port.resume_old_link()
        self.assertTrue(self.db.phone(1)["guard"])
        self.guard()
        self.db.sql("UPDATE phones SET started=started-1500")
        self.port.resume_old_link()
        self.w.tick(farm.profile(4583), farm.profile(4583))
        self.assertFalse(self.db.sql("SELECT * FROM games"))
        self.assertEqual(len(self.db.sql("SELECT * FROM farm_reviews")), 1)
        self.assertFalse(self.db.phone(1)["job"])


class Reconnect(TestCase):
    def setUp(self):
        w = self.w = twin.ParallelRecovery()
        self.addCleanup(w.doCleanups)
        w.setUp()
        self.db = w.db
        self.ports = [w.a, w.b, w.port(5)]

    def inventory_error(self, error):
        stop = threading.Event()
        with (
            patch("services.connected", return_value={"vs": True}),
            patch.object(self.db, "inventory", side_effect=error),
            patch.object(self.db, "start_monitors", side_effect=lambda event: event.set()),
        ):
            self.db.watch(stop)

    @patch("live_phone.time.sleep")
    def test_transient_inventory_loss_three_independent_hands(self, _):
        original = self.db.info["vs"]
        self.inventory_error(services.TemporaryError("PRIVATE"))
        self.assertEqual(self.db.info["vs"], original)
        for port in self.ports:
            self.assertTrue(port._online())
            port.tick()
            port.control.action.assert_called_once()
            self.assertFalse(self.db.phone(port.pid)["guard"])
        self.assertNotIn("PRIVATE", str(self.db.sql("select note from logs")))
        self.db.info["vs"] -= 101
        self.inventory_error(services.TemporaryError("stale"))
        self.assertFalse(any(port._online() for port in self.ports))
        self.w.inventory(*(port.code for port in self.ports))
        self.assertTrue(all(port._online() for port in self.ports))
        self.assertFalse(self.db.info["vs_error"])

    @patch("live_phone.time.sleep")
    def test_after_disconnect_each_read_recovers_without_replay(self, _):
        for port in self.ports:
            port._recover_connection()
            real_capture = port._capture.side_effect
            port._capture.side_effect = ValueError("PRIVATE")
            port.tick()
            port.control.action.assert_not_called()
            self.assertFalse(self.db.phone(port.pid)["guard"])
            port._capture.side_effect = real_capture
            port._setup_retry_at = 0
            port.tick()
            self.assertEqual(port.control.action.call_count, 1)
            self.assertFalse(port.link.interrupted)
        logs = str(self.db.sql("select note from logs"))
        self.assertIn("ValueError", logs)
        self.assertNotIn("PRIVATE", logs)

    def test_permanent_failure_never_uses_last_good_inventory(self):
        self.inventory_error(services.ExternalError("PRIVATE"))
        self.assertFalse(any(port._online() for port in self.ports))

    def test_broken_preview_refreshes_url_and_keeps_original_task(self):
        port = self.ports[0]
        port.s.update(preview="private", frame="broken", task=({2}, time.monotonic()))
        port._capture.side_effect = vsphone.Temporary("PRIVATE")
        with self.assertRaises(vsphone.Temporary):
            port._fresh_capture()
        self.assertNotIn("preview", port.s)
        self.assertNotIn("frame", port.s)
        self.assertIn("task", port.s)

    def test_partial_preview_and_touch_reply_are_retryable_only_as_reads(self):
        controller = vsphone.Controller(Mock(return_value=[]), services.phones)
        session = {"code": "TEST100"}
        with self.assertRaises(vsphone.Temporary):
            controller.frame(session, local=True)
        controller.request.return_value = [{"padCode": "TEST100"}]
        with self.assertRaises(vsphone.Temporary):
            controller._dispatch(session, "simulateTouch", {})
        controller.request.return_value = [{"padCode": "WRONG"}]
        with self.assertRaises(vsphone.PhoneError) as denied:
            controller._dispatch(session, "simulateTouch", {})
        self.assertNotIsInstance(denied.exception, vsphone.Temporary)
        port = self.ports[0]
        port._capture.side_effect = lambda: vsphone.image_info(b"<html>temporary outage</html>")
        for _ in range(2):
            with self.assertRaises(vsphone.Temporary):
                port._fresh_capture()
        with self.assertRaises(vsphone.InvalidPreview):
            port._fresh_capture()

    def test_still_offline_at_deadline_can_only_reconcile(self):
        port = self.ports[0]
        port._recover_connection()
        port.deadline = live.now() - 1
        port.tick()
        self.assertEqual(port.phase, "link_check")
        port.control.action.assert_not_called()
        self.assertFalse(self.db.phone(1)["guard"])
