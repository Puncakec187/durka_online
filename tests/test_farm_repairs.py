"""Reproduce the 1080x2220 slider, lobby transitions and small OCR shifts."""

from unittest import TestCase
from unittest.mock import Mock

import test_farm_create as farm
from PIL import ImageDraw
from test_own_turns import view

import live_phone as lp
import live_turns as vision
import vsphone


def slider(n, x):
    im, g = farm.setup(n)
    ImageDraw.Draw(im).ellipse((x - 53, 275, x + 53, 398), fill=(230, 230, 230))
    return im, g


class Repairs(TestCase):
    def setUp(self):
        self.worker = farm.FarmCreate()
        self.worker.setUp()
        self.addCleanup(self.worker.doCleanups)

    def test_android_back_once_then_profile_even_if_the_lobby_lags(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        worker.tick(farm.ready())
        worker.tick(farm.DEAL)
        worker.db.set("farm", False)
        for _ in range(3):
            worker.tick(farm.ready())
        cmd = worker.port.control.action.call_args.args[1]
        self.assertEqual(cmd, {"frame": 5, "confirm": True, "action": "back"})
        steps = vsphone.touch(cmd["action"], cmd, 1080, 2220)
        self.assertEqual(
            [(s["keyCode"], s["actionType"]) for s in steps], [(4, 0), (4, 1)]
        )
        worker.tick(farm.lobby(), farm.lobby())
        worker.tick(farm.lobby())
        worker.tick(farm.profile(4583), farm.profile(4583))
        self.assertEqual(
            worker.taps(), [lp.CREATE_TABLE, lp.READY, lp.BACK, lp.PROFILE_TAB]
        )
        self.assertEqual(worker.db.stats(0)["lost"], -100)

    def test_result_screen_cannot_be_a_live_hand_or_dialog(self):
        phase = {"phase": "unknown"}
        self.assertFalse(
            vision.finished_table({"phase": "table", "action": "ready", "hand": ["KH"]})
        )
        self.assertFalse(
            vision.finished_table(phase, [farm.label("Победитель", 300, 590)])
        )
        self.assertFalse(vision.finished_table(phase, [farm.label("Ничья", 300, 80)]))
        self.assertFalse(
            vision.finished_table(phase, [farm.label("Вы уверены? Сдаться", 300, 820)])
        )
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        worker.tick(farm.ready())
        worker.tick(farm.DEAL)
        im, _ = farm.ready()
        im.info["words"] = [
            farm.label("Вы", 300, 820),
            farm.label("выиграли!", 420, 820),
        ]
        worker.tick((im, phase))
        worker.tick((im, phase))
        self.assertEqual(worker.taps(), [lp.CREATE_TABLE, lp.READY, lp.BACK])

    def test_lost_back_confirmation_cannot_repeat_or_reenter(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        worker.tick(farm.ready())
        worker.tick(farm.DEAL)
        worker.port.control.action.side_effect = TimeoutError
        worker.tick(farm.ready())
        worker.port.control.action.side_effect = None
        worker.tick(farm.ready())
        self.assertEqual(worker.taps(), [lp.CREATE_TABLE, lp.READY, lp.BACK])

    def test_drag_from_observed_handle_then_verify_exact_stake(self):
        worker = self.worker
        for n in (100, 250, 500):
            x = {100: 77, 250: 167, 500: 233}[n]
            im, g = slider(n, x)
            self.assertEqual(vision.public_stake(im, g, im.info["words"]), n)
            self.assertAlmostEqual(vision.slider_handle(im), x, delta=2)
        worker.db.set("low", 500)
        worker.db.set("high", 500)
        worker.tick(slider(250, 150), slider(250, 150))
        sent = worker.port.control.action.call_args.args[1]
        self.assertEqual(sent["action"], "swipe")
        self.assertEqual((sent["x"], sent["endX"], sent["endY"]), (150, 235, 335))
        worker.tick(slider(500, 233), slider(250, 167))
        self.assertFalse(worker.db.phone(1)["job"])
        worker.tick(slider(500, 233), slider(500, 233))
        self.assertEqual(worker.taps()[-1], lp.CREATE_TABLE)
        self.assertEqual(worker.db.phone(1)["stake"], 500)

    def test_no_tap_on_cancel_or_inactive_confirmation(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        for word in ("Не готов", "Отмена", "Выйти"):
            im, g = farm.ready()
            im.info["words"][0]["s"] = word
            worker.tick((im, g))
        self.assertEqual(worker.taps(), [lp.CREATE_TABLE])

    def test_still_red_button_gets_one_verified_retry(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        im, g = farm.ready()
        im.paste("red", (90, 2065, 269, 2120))
        worker.tick((im, g))
        worker.port.ready_at -= 5
        worker.tick((im, g))
        self.assertEqual(worker.taps().count(lp.READY), 1)
        worker.tick((im, g))
        worker.port.ready_at -= 5
        for _ in range(3):
            worker.tick((im, g))
        self.assertEqual(worker.taps().count(lp.READY), 2)

    def test_returning_red_ready_with_unreadable_price(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        worker.tick(farm.ready())
        first = worker.db.phone(1)["started"]
        im, g = farm.ready(n=None, name="")
        im.info["words"] = []
        worker.tick((im, {"phase": "unknown"}))
        im.paste("red", (90, 2065, 269, 2120))
        im.info["words"] = [farm.label("Готов", 91, 2058), farm.label("lOO?", 895, 15)]
        worker.tick((im, g))
        self.assertEqual(worker.taps(), [lp.CREATE_TABLE, lp.READY])
        im.info["words"].append(farm.label("New", 503, 279))
        worker.tick((im, g))
        self.assertEqual(worker.taps(), [lp.CREATE_TABLE, lp.READY, lp.READY])
        self.assertEqual(worker.db.phone(1)["started"], first)
        self.assertEqual(worker.db.phone(1)["opponent"], "New")
        worker.tick(farm.DEAL)
        worker.tick((im, g))
        self.assertEqual(worker.taps().count(lp.READY), 2)

    def test_changed_price_overrides_verified_red_button(self):
        worker = self.worker
        worker.tick(farm.setup(), farm.setup())
        worker.tick(farm.ready())
        im, g = farm.ready(250, "New")
        im.paste("red", (90, 2065, 269, 2120))
        im.info["words"][-1]["s"] = "250💵"
        with self.assertRaises(lp.Check):
            worker.tick((im, g))
        self.assertEqual(worker.taps().count(lp.READY), 1)

    def test_lead_accepts_small_shift_never_changed_card(self):
        port = self.worker.port
        port.act = Mock()
        a = view("6H 8S 9D", [], "lead")
        b = view("6H 8S 9D", [], "lead", shift=3)
        c = view("6H 8S 9S", [], "lead", shift=3)
        self.assertIsNone(vision.confirm_lead(a, vision.turn(a), c))
        port.read = Mock(return_value=("new", None, b))
        port.play("old", None, a, {"started": 123, "job": "farm"})
        port.act.assert_called_once_with("new", vision.turn(b), "farm")
