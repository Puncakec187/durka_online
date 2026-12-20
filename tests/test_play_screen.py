import unittest
from unittest.mock import patch

from PIL import Image

import play_screen


def row(text, y, x=300):
    words = []
    for token in text.split():
        width = 20 * len(token)
        words.append({"s": token, "x": x, "y": y - 20, "w": width, "h": 40})
        x += width + 20
    return words


TITLE = row("Дурак Онлайн", 280)
PUBLISHER = row("Magic Board", 350)
INSTALL = row("Установить", 700, 440)
APP = TITLE + PUBLISHER
LOGIN = row("Войти через Google Play", 1100, 310)


class PlayScreenTest(unittest.TestCase):
    def recognize(self, ru, en=None, stage="store"):
        image = Image.new("L", (1080, 2220))
        with patch("live_turns.ocr", side_effect=[ru, ru if en is None else en]):
            return play_screen.recognize(image, stage)

    def test_exact_store_listing_across_languages(self):
        ru = TITLE + row("Есть реклама • Покупки в приложении", 410) + INSTALL
        self.assertEqual(self.recognize(ru, PUBLISHER), ("install", (540, 700)))
        en = row("Durak Online", 260) + PUBLISHER + row("Install", 690, 470)
        self.assertEqual(self.recognize(en), ("install", (540, 690)))
        self.assertEqual(
            self.recognize(APP + row("Installing…", 470)), ("downloading", None)
        )

    def test_play_sheet_over_dimmed_store(self):
        header = row("Google Play ×", 980, 48)
        name = row("Дурак Онлайн", 1168, 320)
        publisher = row("Magic Board", 1250, 320)
        caption = row("Есть реклама • Есть платный контент", 1310, 320)
        button = row("Установить", 1715, 440)
        background = row("Premium @ Kids", 360)
        sheet = header + name + publisher + caption + button
        self.assertEqual(
            self.recognize(sheet, background + header + publisher),
            ("install", (540, 1715)),
        )
        for unsafe in (
            name + publisher + button,
            header + name + button,
            header + row("Дурак Онлайн Pro", 1168, 320) + publisher + button,
            header + name + row("Magic Board Ltd", 1250, 320) + button,
            sheet + row("Установить", 1500, 440),
            sheet + row("Реклама", 1480),
            sheet + row("Выберите аккаунт", 1450),
            sheet + row("Купить", 1580),
            sheet + row("user@example.test", 320),
            sheet + row("Пароль", 310),
            sheet + row("@", 1500),
        ):
            self.assertIsNone(self.recognize(unsafe)[1])

    def test_no_action_on_unverified_listing_or_ambiguous_button(self):
        for words in (
            TITLE + INSTALL,
            row("Дурак Онлайн Pro", 280) + PUBLISHER + INSTALL,
            TITLE + row("Magic Board Ltd", 350) + INSTALL,
            TITLE + row("Magic Board", 620) + INSTALL,
            APP + row("Как установить", 660),
            APP + INSTALL + row("Install", 960),
            APP + row("Install", 490, 870),
            APP + row("Install", 1300),
            APP + row("Sponsored", 175) + INSTALL,
            APP + row("Реклама", 540) + INSTALL,
            row("Downloading", 600),
            [],
        ):
            with self.subTest(words=words):
                self.assertEqual(self.recognize(words), ("unknown", None))

    def test_google_sign_in_requires_game_and_explicit_action(self):
        for words in (
            TITLE + LOGIN,
            row("Durak Online", 270) + row("Sign in with Google", 1100, 350),
            TITLE + row("Авторизация", 480) + row("Google Play Игры", 1100, 380),
        ):
            self.assertEqual(
                self.recognize(words, stage="game"), ("google", (540, 1100))
            )
        for words in (
            LOGIN,
            TITLE + row("Google Play Игры", 1100),
            TITLE + LOGIN + row("Sign in with Google", 1350),
            TITLE + row("Авторизоваться", 900),
            APP + INSTALL,
        ):
            self.assertIsNone(self.recognize(words, stage="game")[1])

    def test_sensitive_or_unsupported_prompts_override_buttons(self):
        for stage, background in [("store", APP + INSTALL), ("game", TITLE + LOGIN)]:
            for prompt in (
                "Choose an account",
                "Выберите аккаунт",
                "Согласен",
                "Password",
                "Код подтверждения",
                "Способ оплаты",
                "Allow",
                "Buy",
                "user@example.test",
            ):
                result = self.recognize(background, row(prompt, 1450), stage)
                self.assertEqual(result, ("manual", None))
            for prompt in ("Security requirements", "Несовместимо", "Not compatible"):
                result = self.recognize(background, row(prompt, 1450), stage)
                self.assertEqual(result, ("unsupported", None))
        self.assertEqual(self.recognize(row("Войти", 740)), ("manual", None))
