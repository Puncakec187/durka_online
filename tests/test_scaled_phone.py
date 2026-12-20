"""Synthetic portrait fixtures. No phone or account access."""

import base64
import time
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from test_game_view import encode, profile

import farm_once
import vsphone


class ScaledPhone(TestCase):
    def setUp(self):
        self.api = Mock(return_value=[{"padCode": "mock", "taskId": 2}])
        self.control = vsphone.Controller(self.api, Mock())
        self.session = {
            "code": "mock",
            "preview": "stub",
            "preview_until": time.time() + 60,
        }

    def capture(self, size, local=True):
        self.session.pop("last_capture", None)
        with patch(
            "vsphone.download", return_value=encode(Image.new("RGB", size, "white"))
        ):
            return self.control.frame(self.session, local=local)

    def send(self, frame, action="tap", **args):
        self.control.action(
            self.session,
            {"confirm": True, "frame": frame["frame"], "action": action, **args},
        )
        return self.api.call_args.args[1]

    def test_google_play_tap_on_third_phone(self):
        frame = self.capture((1080, 2340))
        self.assertEqual(frame["image"].size, (1080, 2220))
        self.assertEqual((frame["width"], frame["height"]), (1080, 2220))
        payload = self.send(frame, x=540, y=740, width=99, height=99)
        self.assertEqual((payload["width"], payload["height"]), (1080, 2340))
        self.assertEqual(
            [(p["x"], p["y"]) for p in payload["positions"]], [(540, 780)] * 2
        )

    def test_swipe_every_point_and_last_pixel(self):
        frame = self.capture((720, 1280))
        with self.assertRaises(vsphone.PhoneError):
            self.send(frame, "swipe", x=1, y=2, endX=1080, endY=50)
        points = self.send(frame, "swipe", x=1079, y=2219, endX=540, endY=1110)[
            "positions"
        ]
        self.assertEqual((points[0]["x"], points[0]["y"]), (719, 1279))
        self.assertEqual((points[-1]["x"], points[-1]["y"]), (360, 640))
        self.assertEqual(len(points), 12)
        self.assertTrue(
            all(360 <= p["x"] < 720 and 640 <= p["y"] < 1280 for p in points)
        )

    def test_browser_frame_replaces_transform(self):
        old = self.capture((1080, 2340))
        browser = self.capture((720, 1280), local=False)
        self.assertEqual((browser["width"], browser["height"]), (720, 1280))
        with self.assertRaises(vsphone.PhoneError):
            self.send(old, x=123, y=600)
        event = self.send(browser, x=123, y=600)["positions"][0]
        self.assertEqual((event["x"], event["y"]), (123, 600))

    def test_orientation_change_or_unexpected_device(self):
        old = self.capture((720, 1560))
        for size in [(2340, 1080), (900, 900), (300, 650), (720, 2400)]:
            with self.assertRaises(vsphone.UnsupportedScreen):
                self.capture(size)
            self.assertNotIn("frame", self.session)
        with self.assertRaises(vsphone.PhoneError):
            self.send(old, x=50, y=70)
        self.api.assert_not_called()

    def test_profile_fixed_header_and_footer(self):
        # A taller game surface with identical controls at the top and bottom.
        original = profile()
        tall = Image.new("RGB", (1080, 2340), (76, 115, 150))
        tall.paste(original.crop((0, 0, 1080, 1100)))
        tall.paste(original.crop((0, 1500, 1080, 2220)), (0, 1620))
        for size in [(1080, 2340), (720, 1560)]:
            image, game, layout = vsphone.local_frame(encode(tall.resize(size)), *size)
            self.assertEqual(game, {"phase": "profile", "credits": 4999, "coins": 25})
            self.assertEqual(image.size, (1080, 2220))
            self.assertEqual(
                layout.native(810, 342),
                (round(size[0] * 810 / 1080), round(size[0] * 342 / 1080)),
            )
            self.assertEqual(layout.native(138, 2095)[1], round(size[1] * 2215 / 2340))

    def test_profile_when_the_entire_game_is_scaled(self):
        # With this layout the landmarks also fit the fixed header, while
        # the banknote and coin figures are shifted by different amounts.
        for size in ((1080, 2340), (720, 1560), (1080, 2400)):
            for credits, coins in ((4999, 25), (3276, 86), (10427, 0)):
                with self.subTest(size=size, credits=credits, coins=coins):
                    image = profile(credits, coins).resize(size)
                    _, game, layout = vsphone.local_frame(encode(image), *size)
                    self.assertEqual(
                        game, {"phase": "profile", "credits": credits, "coins": coins}
                    )
                    self.assertEqual(
                        layout.native(810, 341),
                        (round(size[0] * 810 / 1080), round(size[1] * 341 / 2220)),
                    )

    def test_missing_counter_on_tall_screen_does_not_confirm_profile(self):
        image = profile()
        image.paste("white", (700, 288, 840, 392))
        _, game, _ = vsphone.local_frame(encode(image.resize((1080, 2340))), 1080, 2340)
        self.assertEqual(game, {"phase": "profile"})

    def test_trial_uses_native_coordinates_once(self):
        trial = object.__new__(farm_once.SingleGame)
        trial.link = Mock(interrupted=False)
        trial.link.read.side_effect = lambda capture: capture()
        trial.created = trial.dealt = False
        trial.nframes = trial.actions = trial.last = 0
        trial.verify = trial.wait_task = Mock()
        trial.ref = "stub"
        image = encode(Image.new("RGB", (720, 1560)))
        trial.call = Mock(
            return_value={
                "frame": "token",
                "width": 720,
                "height": 1560,
                "pending": False,
                "image": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
            }
        )
        frame, im = trial.frame()
        self.assertEqual(im.size, (1080, 2220))
        trial.send(frame, (138, 2095), "profile")
        payload = trial.call.call_args.kwargs
        self.assertEqual((payload["x"], payload["y"]), (92, 1472))
