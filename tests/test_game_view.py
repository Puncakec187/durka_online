"""Artificial color patches and local fonts only. No account data or saved frames."""

import io
import unittest
from unittest.mock import patch

import game_view as gv
import services
import vsphone


def encode(image):
    file = io.BytesIO()
    image.save(file, format="JPEG", quality=80)
    return file.getvalue()


def balance(image, number, y):
    try:
        font = gv.ImageFont.truetype("arial.ttf", 90)
    except OSError:
        try:
            font = gv.ImageFont.truetype("DejaVuSans.ttf", 90)
        except OSError:
            font = gv.ImageFont.load_default(size=90)
    for i, digit in enumerate(reversed(str(number))):
        glyph = gv.Image.new("L", (120, 140))
        gv.ImageDraw.Draw(glyph).text((5, 5), digit, font=font, fill=255)
        width = 24 if digit == "1" else 36
        glyph = glyph.crop(glyph.getbbox()).resize((width, 65))
        right = 820 - i * 43 - (i // 3) * 24
        image.paste((202, 9, 15), (right-width, y-32, right, y+33), glyph)


def profile(credits=4999, coins=25):
    image = gv.Image.new("RGB", (1080, 2220), (76, 115, 150))
    draw = gv.ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1080, 460), fill="white")
    draw.rectangle((850, 144, 940, 235), fill=(251, 198, 62))
    draw.rectangle((855, 295, 935, 385), fill=(220, 244, 164))
    draw.rectangle((515, 510, 555, 570), fill="white")
    draw.rectangle((347, 613, 670, 640), fill="white")
    draw.rectangle((0, 2010, 1080, 2220), fill="white")
    draw.rectangle((75, 2040, 160, 2155), fill="black")
    balance(image, coins, 191)
    balance(image, credits, 341)
    return image


@unittest.skipIf(gv.Image is None, "optional Pillow not installed")
class GameRecognition(unittest.TestCase):
    def test_digits_and_spacing(self):
        for credits, coins in [(4999, 25), (0, 0), (123456, 7890), (102, 3), (1234567, 42), (9876543210, 123456)]:
            with self.subTest(credits=credits, coins=coins):
                result = gv.analyze(encode(profile(credits, coins)))
                self.assertEqual(result, {"phase": "profile", "credits": credits, "coins": coins})

    def test_narrow_one_at_end_of_balance(self):
        # Header positions from the phone: the last two right edges are
        # 33 px apart, but the centres are still about one digit apart.
        for offset, expected in ((9, 4991), (15, None)):
            image = profile(4991)
            row = image.crop((286, 293, 836, 389))
            gv.ImageDraw.Draw(image).rectangle((286, 293, 836, 389), fill="white")
            image.paste(row.crop((0, 0, 492, 96)), (286 + offset, 293))
            image.paste(row.crop((510, 0, 550, 96)), (795, 293))
            self.assertEqual(gv._counter(image, 341), expected)

    def test_incomplete_or_damaged_digits(self):
        for box in [(740, 155, 821, 227), (742, 303, 781, 380), (800, 318, 828, 381)]:
            image = profile()
            gv.ImageDraw.Draw(image).rectangle(box, fill="white")
            self.assertEqual(gv.analyze(encode(image)), {"phase": "profile"})
        self.assertEqual(gv.analyze(encode(profile(12345678901))), {"phase": "profile"})
        self.assertEqual(gv.analyze(encode(profile(123, 1234567))), {"phase": "profile"})

    def test_coin_topup_icon_is_not_a_leading_digit(self):
        image = profile()
        draw = gv.ImageDraw.Draw(image)
        draw.rectangle((455, 187, 510, 194), fill="red")
        draw.rectangle((479, 162, 487, 220), fill="red")
        self.assertEqual(gv.analyze(encode(image))["coins"], 25)
        draw.rectangle((455, 162, 510, 220), fill="red")
        self.assertEqual(gv.analyze(encode(image)), {"phase": "profile"})

    def test_other_screens_and_modal(self):
        self.assertEqual(gv.analyze(b"corrupt image"), {"phase": "unknown"})
        image = profile()
        self.assertEqual(gv.analyze(encode(image.resize((720, 1280)))), {"phase": "unknown"})
        gv.ImageDraw.Draw(image).rectangle((130, 800, 930, 1560), fill="white")
        self.assertEqual(gv.analyze(encode(image)), {"phase": "unknown"})

    def test_registration_does_not_depend_on_avatar_or_name(self):
        image = gv.Image.new("RGB", (1080, 2220), (75, 115, 155))
        draw = gv.ImageDraw.Draw(image)
        for rect in [(210, 530, 870, 570), (250, 1540, 850, 1560), (373, 2015, 700, 2040)]:
            draw.rectangle(rect, fill="white")
        self.assertEqual(gv.analyze(encode(image)), {"phase": "unknown"})
        draw.rectangle((280, 1820, 800, 1840), fill=(240, 230, 36))
        self.assertEqual(gv.analyze(encode(image)), {"phase": "registration"})

    @patch("vsphone.download")
    @patch("services.vs_request")
    def test_status_from_real_controller_and_mock_phone(self, request, download):
        code = "PRIVATE-CODE"
        request.side_effect = [
            [{"padCode": code, "cvmStatus": 100}],
            [{"padCode": code, "url": "https://private-url", "success": True}],
        ]
        download.return_value = encode(profile())
        message = services.check_service("game")
        self.assertIn("4 999", message)
        self.assertIn("25", message)
        self.assertNotIn("PRIVATE", message)
        self.assertNotIn("url", message)
        self.assertEqual([x.args[0] for x in request.call_args_list],
                         ["userPadList", "getLongGenerateUrl"])


class GameConnection(unittest.TestCase):
    @patch("game_view.Image", None)
    def test_missing_pillow(self):
        self.assertEqual(gv.analyze(b""), {"phase": "unavailable"})

    @patch("services.vs_request")
    def test_do_not_guess_device(self, request):
        devices = [{"padCode": f"PRIVATE-{i}", "cvmStatus": 100} for i in [1, 2]]
        for rows in [[], devices, [{"padCode": "PRIVATE-ID", "cvmStatus": 102}]]:
            request.reset_mock()
            request.return_value = rows
            result = services.check_service("game")
            request.assert_called_once_with("userPadList")
            self.assertNotIn("PRIVATE", result)

    @patch("services.vs_request", side_effect=vsphone.PhoneError("private-url"))
    def test_connection_error(self, request):
        message = services.check_service("game")
        self.assertNotIn("private-url", message)
        self.assertIn("недоступен", message)
