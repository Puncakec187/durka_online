import io
import json
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import services
import tg_panel
from engine import Store


def buttons(content):
    return [b for row in content["reply_markup"]["inline_keyboard"] for b in row]


class TelegramTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "panel.db")
        for p in [
            patch.dict(
                services.KEYS,
                {
                    "TELEGRAM_TOKEN": "987:mock-secret",
                    "TELEGRAM_OWNER": "42",
                    "FUNPAY_GOLDEN_KEY": "mock-session",
                    "VSPHONE_KEY": "mock-key",
                    "VSPHONE_SECRET": "mock-sk",
                },
                clear=True,
            ),
            patch("services.tg_call"),
            patch("services.fetch", side_effect=AssertionError("unexpected network call")),
        ]:
            p.start()
            self.addCleanup(p.stop)
        self.bot = services.TelegramBot(self.store)
        self.panel = self.bot.panel
        self.owner = {"id": 42}
        self.chat = {"type": "private", "id": 42}

    def message(self, text, **kwargs):
        msg = {"text": text, "chat": self.chat, "from": self.owner, "date": self.bot.started}
        self.bot.update({"message": {**msg, **kwargs}})

    def click(self, data, **kwargs):
        msg = {"message_id": 121, "chat": self.chat, "from": {"id": 987}, "date": 5}
        q = {"id": "click", "message": msg, "from": self.owner, "data": data}
        self.bot.update({"callback_query": {**q, **kwargs}})

    def test_owner_gets_keyboard_and_scoped_commands(self):
        self.message("/start")
        sent, commands = services.tg_call.call_args_list
        self.assertEqual(sent.args[0], "sendMessage")
        self.assertEqual(sent.args[1]["chat_id"], "42")
        self.assertIn("Пауза", sent.args[1]["text"])
        self.assertIn("tf:services", [b["callback_data"] for b in buttons(sent.args[1])])
        self.assertEqual(commands.args[0], "setMyCommands")
        self.assertEqual(commands.args[1]["scope"], {"type": "chat", "chat_id": "42"})
        self.message("/status")
        self.assertEqual(services.tg_call.call_count, 3)

    def test_private_guard(self):
        data = "tf:" + self.panel.action("running", True, "menu")
        self.message("/run", **{"from": {"id": 8}})
        self.message("/run", date=self.bot.started - 50)
        self.click(data, **{"from": {"id": 8}})
        for chat, sender in [
            ({"type": "group", "id": 42}, 987),
            ({"type": "private", "id": 8}, 987),
            (self.chat, 405),
        ]:
            self.click(data, message={"chat": chat, "from": {"id": sender}, "message_id": 3})
        self.assertFalse(self.store.snapshot()["settings"]["running"])
        services.tg_call.assert_not_called()

    def test_old_message_button_edits_and_acknowledges(self):
        self.click("tf:players")
        ack, edit = services.tg_call.call_args_list
        self.assertEqual(ack.args, ("answerCallbackQuery", {"callback_query_id": "click"}))
        self.assertEqual(edit.args[0], "editMessageText")
        self.assertEqual(edit.args[1]["message_id"], 121)
        self.assertIn("Trefa_01", edit.args[1]["text"])

    def test_idempotent_actions_and_old_buttons(self):
        old = tg_panel.Panel(self.store, {}, Mock())
        self.click("tf:" + old.action("running", True, "menu"))
        self.click("tf:set.topup.1.menu." + self.panel.session)
        self.assertFalse(self.store.snapshot()["settings"]["running"])
        for key in ["running", "delivery", "farming"]:
            enabled = not self.store.snapshot()["settings"][key]
            cmd = "tf:" + self.panel.action(key, enabled, "control")
            self.click(cmd)
            self.click(cmd)
            self.assertEqual(self.store.snapshot()["settings"][key], enabled)

    def test_commands_work(self):
        self.message("/run")
        self.assertTrue(self.store.snapshot()["settings"]["running"])
        self.message("/pause")
        self.assertFalse(self.store.snapshot()["settings"]["running"])
        for key in tg_panel.COMMANDS:
            self.message("/" + key)
            self.assertEqual(services.tg_call.call_args.args[0], "sendMessage")

    def test_pages_amounts_and_limits(self):
        for i in range(6):
            self.store.create(100000, "Guest", "EXAMPLE" + str(i), True)
        self.store.control("running", {"enabled": True})
        self.store.tick()
        first = self.panel.render("orders")
        self.assertIn("Страница 1 из 2", first["text"])
        self.assertIn("tf:orders.active.1", [b["callback_data"] for b in buttons(first)])
        self.assertIn("Страница 2 из 2", self.panel.render("orders.active.99")["text"])
        for route in [*tg_panel.COMMANDS, "orders.active.1", "orders.all.0"]:
            content = self.panel.render(route)
            ElementTree.fromstring("<root>" + content["text"] + "</root>")
            self.assertLessEqual(len(content["text"]), 4096)
            for b in buttons(content):
                self.assertLessEqual(len(b["callback_data"].encode()), 64)
                self.assertTrue(b["callback_data"].startswith("tf:"))
            self.assertNotIn("mock-", json.dumps(content))

    @patch("services.vs_request")
    @patch("services.sales")
    def test_connections_only_on_request_and_without_private_data(self, sales, vs):
        vs.return_value = [
            {
                "cvmStatus": 100,
                "padCode": "AC1234567",
                "padName": "private-name",
                "signExpirationTime": "2027-01-02 03:04:05",
            }
        ]
        sales.return_value = [{"title": "private-title", "id": "private-id"}]
        self.click("tf:services")
        self.click("tf:check.vs.old")
        vs.assert_not_called()
        sales.assert_not_called()
        for _ in range(2):
            self.click("tf:check.vs." + self.panel.session)
        self.click("tf:check.funpay." + self.panel.session)
        vs.assert_called_once_with("userPadList")
        sales.assert_called_once_with()
        result = services.tg_call.call_args.args[1]["text"]
        self.assertIn("1 телефон · в норме", result)
        self.assertIn("2027-01-02", result)
        self.assertIn("странице — 1", result)
        self.assertNotIn("private-", result)
        self.assertNotIn("4567", result)

    @patch("services.sales", side_effect=services.ExternalError("secret"))
    def test_connection_errors_redacted(self, sales):
        self.click("tf:check.funpay." + self.panel.session)
        self.assertNotIn("secret", str(services.tg_call.call_args_list))

    def test_no_disabled_connection_buttons(self):
        self.panel.configured = {}
        self.click("tf:check.vs." + self.panel.session)
        data = services.tg_call.call_args.args[1]
        self.assertEqual([b["callback_data"] for b in buttons(data)], ["tf:menu"])

    def test_game_is_read_only_on_current_private_request(self):
        check = self.panel.check = Mock(return_value="Кредиты   4 999\nМонеты    25")
        route = "tf:check.game." + self.panel.session
        self.message("/game")
        self.click("tf:check.game.old")
        self.click(route, **{"from": {"id": 8}})
        check.assert_not_called()
        self.click(route)
        check.assert_called_once_with("game")
        self.assertIn("4 999", services.tg_call.call_args.args[1]["text"])
        self.click(route)
        check.assert_called_once_with("game")
        self.assertNotIn("4 999", services.tg_call.call_args.args[1]["text"])
        self.panel.results["game"] -= 10
        check.return_value = "Не удалось получить кадр."
        self.click(route)
        self.assertNotIn("4 999", services.tg_call.call_args.args[1]["text"])
        self.assertIn("получить кадр", services.tg_call.call_args.args[1]["text"])
        self.panel.configured = {}
        self.click(route)
        self.assertEqual(check.call_count, 2)

    def test_polling_receives_callbacks(self):
        stop = threading.Event()
        health = {}

        def fake_api(method, params):
            if method == "getUpdates":
                self.assertIn("callback_query", params["allowed_updates"])
                stop.set()
                return []
            self.fail(method)

        services.tg_call.side_effect = fake_api
        services.telegram(self.store, stop, health)
        self.assertEqual(health["tg"], "На связи")

    def test_duplicate_refresh(self):
        services.tg_call.side_effect = [True, services.UnchangedMessage()]
        self.click("tf:menu")
        self.assertEqual(services.tg_call.call_count, 2)

    def test_completion_card_has_navigation(self):
        self.bot.completed(2)
        payload = services.tg_call.call_args.args[1]
        self.assertIn("заказов — 2", payload["text"])
        self.assertIn("tf:orders.all.0", [b["callback_data"] for b in buttons(payload)])


class TransportTests(unittest.TestCase):
    @patch("services.urllib.request.build_opener")
    def test_telegram_not_modified_error(self, builder):
        uri = "https://api.telegram.org/bot123:example/editMessageText"
        builder.return_value.open.side_effect = urllib.error.HTTPError(
            uri,
            400,
            "bad request",
            {},
            io.BytesIO(b'{"description":"Bad Request: message is not modified"}'),
        )
        with self.assertRaises(services.UnchangedMessage):
            services.fetch(uri, {})
