import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import live
import live_market as m
import live_phone
import live_turns as turns
import live_ui


def paid(**kwargs):
    r = {
        "oid": "A123",
        "buyer": "Buyer",
        "uid": "101",
        "amount": 10000,
        "kopecks": 520,
        "ts": live.now(),
        "state": "paid",
    }
    return dict(r, **kwargs)


class RealFlow(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        self.db.ingest([paid()])
        self.ui = live_ui.Panel(self.db)
        self.db.sql(
            "INSERT INTO phones(id,key,suffix,online,enabled,seen,balance,nick,phase) VALUES(1,?,'…0001',1,1,?,25000,'Trefa','profile')",
            (live.identifier("DEVICE0001"), live.now()),
        )
        self.db.refs[1] = "DEVICE0001"
        self.db.info.update(vs=live.now(), offers=0)
        self.db.set("server", "Топаз")

    def test_dashboard_only_live(self):
        s = self.db.summary()
        self.assertEqual(s["pending"], 1)
        self.assertEqual(s["today"]["n"], 0)
        self.assertFalse(s["farm"] or s["delivery"] or s["chat"])
        self.assertEqual(len(self.db.sql("SELECT * FROM drafts")), 10)
        for route in [
            "menu",
            "farm",
            "settings",
            "orders",
            "phones",
            "phone.1",
            "logs",
            "help",
            "lots",
            "lot.10000",
            "blocks",
            "stakes.low",
            "services",
        ]:
            body, keys, rich = self.ui.render(route)
            self.assertNotIn("Симуляция", body)
            self.assertLess(len(body), 1024)
            self.assertNotIn("DEVICE0001", body)
            if rich:
                self.assertIsInstance(rich, str)
                self.assertNotIn("<img", rich)
            for row in keys:
                for btn in row:
                    self.assertLessEqual(len(btn.get("callback_data", "").encode()), 64)

    def test_closed_and_refund(self):
        self.db.ingest([paid(state="closed")])
        self.assertEqual(self.db.summary()["today"]["money"], 520)
        self.db.ingest([paid(state="closed")])
        self.assertEqual(self.db.summary()["today"]["n"], 1)
        self.db.ingest([paid(state="refund")])
        self.assertEqual(self.db.summary()["today"]["n"], 0)
        self.assertEqual(self.db.summary()["pending"], 0)

    @patch("live_market.chat_for")
    def test_auto_dialog(self, chat):
        messages = [(1, "101", "old")]
        out = []
        chat.return_value = messages, out.append
        self.db.contact("A123")
        chat.assert_not_called()
        self.db.set("chat", True)
        self.db.contact("A123")
        self.assertEqual(self.db.order("A123")["stage"], "nick")
        for mid, answer, stage in [
            (2, "Player", "nick_ok"),
            (3, "−", "nick"),
            (4, "Player2", "nick_ok"),
            (5, "+", "balance"),
            (6, "1000", "balance_ok"),
            (7, "+", "queue"),
        ]:
            messages.append((mid, "101", answer))
            self.db.contact("A123")
            self.assertEqual(self.db.order("A123")["stage"], stage)
        self.db.allocate()
        self.assertEqual(self.db.phone(1)["job"], "")
        self.db.set("delivery", True)
        self.db.allocate()
        self.db.contact("A123")
        self.assertIn("Топаз", out[-1])
        self.assertEqual(self.db.phone(1)["stake"], 1000)
        self.db.sql("UPDATE phones SET started=? WHERE id=1", (live.now() - 14,))
        self.db.record(1, -1000, 900)
        self.assertEqual(self.db.order("A123")["verified"], 900)
        self.db.record(1, -1000, 900)
        self.db.contact("A123")
        self.assertIn("900 из 10000", out[-1])
        self.assertEqual(self.db.order("A123")["stage"], "queue")
        self.assertEqual(self.db.summary()["today"]["games"], 0)

    def enable(self):
        self.db.set("delivery", True)
        self.db.set("chat", True)
        self.db.update_order("A123", stage="queue", wallet=500, nick="Friend")

    def test_underfunded(self):
        self.enable()
        self.db.sql("UPDATE phones SET balance=4999")
        self.assertFalse(self.db.waiting_for(self.db.phone(1)))
        self.db.allocate()
        self.assertEqual(self.db.order("A123")["stage"], "queue")
        self.assertEqual(self.db.phone(1)["job"], "")

    def test_delivery_readiness_rechecked_before_enabling(self):
        issues, _ = self.db.readiness()
        self.assertFalse(issues)
        _, keys, _ = self.ui.change("switch.delivery")
        confirmation = keys[0][0]["callback_data"].split(":")[-1]
        self.db.sql("UPDATE phones SET balance=4999")
        text, _, _ = self.ui.change(confirmation)
        self.assertIn("не хватает 5 001", text)
        self.assertFalse(self.db.config()["delivery"] or self.db.config()["chat"])
        self.db.set("reserve", 100)
        self.db.set("server", "")
        self.db.sql("UPDATE phones SET enabled=0,nick=''")
        text, _, _ = self.ui.change("check")
        for expected in ["5 101", "не выбран", "задайте ник", "игровой сервер"]:
            self.assertIn(expected, text)
        self.db.set("mode", "private")
        self.assertNotIn("задайте ник", self.ui.change("check")[0])

    def test_wait_for_deal_no_second_ready(self):
        port = live_phone.Port(self.db, 1, "DEVICE0001")
        self.db.set("farm", True)
        self.db.sql("UPDATE phones SET job='farm',started=?", (live.now(),))
        port.phase = "await_deal"
        g = {"phase": "table", "action": "ready"}
        with (
            patch.object(port, "read", return_value=({}, None, g)),
            patch.object(port, "act") as act,
        ):
            port.tick()
            act.assert_not_called()
            self.assertEqual(port.phase, "await_deal")
            g.update(action="wait", uncertain=True)
            port.tick()
            self.assertEqual(port.phase, "playing")
            act.assert_not_called()

    def test_receipt_must_be_verified(self):
        self.enable()
        self.db.allocate()
        self.db.update_order("A123", stage="play")
        self.db.sql("UPDATE phones SET started=? WHERE id=1", (live.now(),))
        self.db.record(1, -500)
        self.assertEqual(self.db.order("A123")["stage"], "review")
        self.assertEqual(self.db.order("A123")["verified"], 0)
        self.assertTrue(self.db.phone(1)["guard"])
        self.db.allocate()
        self.assertEqual(self.db.phone(1)["job"], "")

    @patch("live_market.chat_for")
    def test_no_retry_after_ambiguous_network(self, read):
        self.db.set("chat", True)
        from unittest.mock import Mock

        send = Mock(side_effect=TimeoutError)
        read.return_value = ([], send)
        self.db.contact("A123")
        self.db.contact("A123")
        send.assert_called_once()
        self.assertEqual(self.db.order("A123")["stage"], "review")

    @patch("live_market.chat_for")
    def test_scoped_chat(self, read):
        self.db.set("chat", True)
        self.db.ingest([paid(), paid(oid="A102")])
        self.db.contact("A123")
        read.assert_not_called()
        self.db.ingest([paid(state="refund")])
        self.db.contact("A123")
        read.assert_not_called()

    def test_confirmation_and_pause(self):
        _, kb, _ = self.ui.change("switch.farm")
        cmd = kb[0][0]["callback_data"].split(":")[-1]
        self.assertFalse(self.db.config()["farm"])
        self.ui.change(cmd)
        self.assertTrue(self.db.config()["farm"])
        self.ui.off()
        self.ui.change(cmd)
        self.assertFalse(self.db.config()["farm"])
        self.assertTrue(self.db.halt)

    @patch("services.tg_call")
    def test_no_unknown_senders(self, tg):
        self.ui.owner = "42"
        self.ui.bot = "999"
        msg = {
            "from": {"id": 77},
            "chat": {"id": 42, "type": "private"},
            "text": "/menu",
            "date": live.now(),
        }
        self.ui.update({"message": msg})
        tg.assert_not_called()
        msg["from"]["id"] = 999
        msg["message_id"] = 4
        self.ui.update(
            {
                "callback_query": {
                    "id": 44,
                    "from": {"id": 42},
                    "message": msg,
                    "data": "tf4:old:switch.farm",
                }
            }
        )
        self.assertFalse(self.db.config()["farm"])
        self.assertEqual(tg.call_args.args[0], "answerCallbackQuery")

    def test_block_and_game(self):
        for _ in range(3):
            self.db.sql(
                "UPDATE phones SET started=?,opponent='Guest',job='farm' WHERE id=1",
                (live.now() - 10,),
            )
            self.db.record(1, -100)
        self.assertTrue(self.db.one("SELECT 1 FROM blocks WHERE norm='guest'"))
        self.assertEqual(self.db.summary()["today"]["total"], -300)
        self.assertEqual(self.db.summary()["week"]["games"], 3)

    def test_phone_stop(self):
        port = live_phone.Port(self.db, 1, "DEVICE0001")
        self.assertFalse(port.allowed("farm"))
        self.db.set("farm", True)
        self.assertTrue(port.allowed("farm"))
        self.db.refs[1] = "OTHER"
        self.assertFalse(port.allowed("farm"))

    def test_manual_control_waits_for_pause(self):
        from unittest.mock import Mock

        control = Mock()
        self.db.set("farm", True)
        with self.assertRaises(ValueError):
            self.db.manual_action(control, {})
        self.db.sql("UPDATE phones SET job='farm',started=1")
        self.db.set("farm", False)
        with self.assertRaises(ValueError):
            self.db.manual_action(control, {})
        control.handle.assert_not_called()
        self.ui.off()
        self.db.manual_action(control, {})
        control.handle.assert_called_once_with("action", {})

    def test_pause_during_send_and_refund(self):
        self.enable()
        self.db.allocate()
        with patch("live_market.chat_for", return_value=([], lambda _: self.ui.off())):
            self.db.contact("A123")
        self.assertEqual(self.db.order("A123")["stage"], "review")
        self.assertTrue(self.db.phone(1)["guard"])
        self.db.ingest([paid(state="refund")])
        self.assertEqual(self.db.phone(1)["oid"], "")
        self.assertEqual(self.db.summary()["pending"], 0)
        port = self.db.ports[1] = live_phone.Port(self.db, 1, "DEVICE0001")
        port.phase = "waiting"
        _, keys, _ = self.ui.change("reset.1")
        self.ui.change(keys[0][0]["callback_data"].split(":")[-1])
        self.assertEqual(port.phase, "")
        self.assertFalse(self.db.phone(1)["enabled"])

    @patch("services.tg_call")
    def test_live_text_menu_and_callback(self, tg_call):
        self.ui.owner = "42"
        self.ui.bot = "999"
        msg = {
            "from": {"id": 42},
            "chat": {"id": 42, "type": "private"},
            "text": "/menu",
            "date": live.now(),
        }
        self.ui.update({"message": msg})
        method, payload = tg_call.call_args_list[0].args
        self.assertEqual(method, "sendRichMessage")
        self.assertNotIn("photo", payload)
        html = payload["rich_message"]["html"]
        self.assertEqual(html.count("<table striped compact>"), 2)
        for label in (
            "Durak Credits",
            "Продажи",
            "Сегодня",
            "7 дней",
            "Телефон 1",
            "25 К",
            "На сверке",
        ):
            self.assertIn(label, html)
        self.assertNotIn("<img", html)
        route = payload["reply_markup"]["inline_keyboard"][1][0]["callback_data"]

        def click(data):
            self.ui.update(
                {
                    "callback_query": {
                        "id": "test",
                        "from": {"id": 42},
                        "data": data,
                        "message": {
                            "chat": msg["chat"],
                            "message_id": 11,
                            "from": {"id": 999},
                        },
                    }
                }
            )
            method, body = tg_call.call_args.args
            self.assertEqual(method, "editMessageText")
            self.assertEqual(body["message_id"], 11)
            self.assertNotIn("media", body)
            return body

        farm = click(route)
        self.assertIn("Фарм кредитов", farm["rich_message"]["html"])
        self.assertIn("Выиграно", farm["rich_message"]["html"])
        self.assertFalse(self.db.config()["farm"])
        self.assertIn(
            "Телефоны", click(self.ui.button("", "phones")["callback_data"])["text"]
        )
        self.assertIn(
            "Продажи",
            click(self.ui.button("", "menu")["callback_data"])["rich_message"]["html"],
        )

    @patch("services.tg_call")
    def test_old_photo_always_opens_fresh_menu_without_applying_action(self, tg):
        self.ui.owner, self.ui.bot = "42", "999"
        for action in ("switch.farm", "switch.delivery", "device.1", "yes.somekey"):
            tg.reset_mock()
            self.ui.update(
                {
                    "callback_query": {
                        "id": "old",
                        "from": {"id": 42},
                        "data": "tf4:deadbeef:" + action,
                        "message": {
                            "from": {"id": 999},
                            "chat": {"type": "private", "id": 42},
                            "message_id": 5,
                            "photo": [{}],
                        },
                    }
                }
            )
            self.assertEqual(
                [x.args[0] for x in tg.call_args_list],
                ["answerCallbackQuery", "sendRichMessage", "editMessageReplyMarkup"],
            )
            self.assertIn(
                "Продажи", tg.call_args_list[1].args[1]["rich_message"]["html"]
            )
            self.assertEqual(
                tg.call_args.args[1]["reply_markup"]["inline_keyboard"], []
            )
            self.assertFalse(self.db.config()["farm"] or self.db.config()["delivery"])
            self.assertTrue(self.db.phone(1)["enabled"])

    def test_dashboard_live_totals_and_escaping(self):
        self.db.ingest([paid(state="closed")])
        self.db.sql("UPDATE phones SET balance=4991")
        self.db.sql(
            "INSERT INTO games(phone,ts,delta,seconds) VALUES(1,?,-104,417)",
            (live.now(),),
        )
        text, _, rich = self.ui.render("menu", "Значение <x> & 2")
        for version in (text, rich):
            for value in (
                "1 заказ",
                "5,20 ₽",
                "10 К",
                "4 991",
                "-104",
                "&lt;x&gt; &amp; 2",
            ):
                self.assertIn(value, version)
        self.db.info.update(partial=True)
        text, _, rich = self.ui.render("menu")
        for version in (text, rich):
            self.assertIn("Нет полной сводки", version)
            self.assertNotIn("5,20 ₽", version)
            self.assertIn("4 991", version)
        self.db.sql("DELETE FROM phones")
        self.assertIn("Нет данных VSPhone", self.ui.render("farm")[2])

    @patch("services.tg_call")
    def test_plain_fallback_never_duplicates_on_timeout(self, tg):
        err = live_ui.services.ExternalError
        tg.side_effect = [err("HTTP 400"), {"message_id": 21}, {}]
        self.ui.deliver(self.ui.render("menu"))
        self.ui.deliver(self.ui.render("farm"), {"message_id": 21})
        self.assertEqual(
            [c.args[0] for c in tg.call_args_list],
            ["sendRichMessage", "sendMessage", "editMessageText"],
        )
        self.assertIn("<pre>", tg.call_args.args[1]["text"])
        self.assertEqual(tg.call_args.args[1]["message_id"], 21)
        tg.reset_mock()
        self.ui.rich_enabled = True
        tg.side_effect = err("HTTP 504")
        with self.assertRaises(err):
            self.ui.deliver(self.ui.render("menu"))
        tg.assert_called_once()
        tg.reset_mock()
        tg.side_effect = live_ui.services.UnchangedMessage
        self.ui.deliver(self.ui.render("menu"), {"message_id": 21})
        tg.assert_called_once()
        self.assertTrue(self.ui.rich_enabled)

    @patch("services.tg_call")
    def test_refresh_updates_same_message_and_stops_on_navigation(self, tg):
        self.ui.owner, self.ui.bot = "42", "999"

        def click(action):
            self.ui.update(
                {
                    "callback_query": {
                        "id": "click",
                        "from": {"id": 42},
                        "data": self.ui.button("", action)["callback_data"],
                        "message": {
                            "from": {"id": 999},
                            "chat": {"type": "private", "id": 42},
                            "message_id": 22,
                        },
                    }
                }
            )

        click("sync.farm")
        self.assertTrue(self.db.refresh.is_set())
        self.db.sql("UPDATE phones SET balance=4991")
        self.db.info.update(vs=live.now(), sales=live.now())
        self.ui.finish_refresh()
        method, body = tg.call_args.args
        self.assertEqual((method, body["message_id"]), ("editMessageText", 22))
        self.assertIn("Фарм кредитов", body["rich_message"]["html"])
        self.assertIn("4 991", body["rich_message"]["html"])
        self.ui.last_sync = 0
        click("sync")
        click("phones")
        tg.reset_mock()
        self.ui.finish_refresh()
        tg.assert_not_called()

    @patch("services.tg_call")
    def test_menu_sent_only_on_explicit_single_startup(self, tg):
        import threading

        self.db.notifications.clear()  # Ignore the paid order from setUp.
        self.db.info.update(sales=live.now(), vs=live.now(), offers=0)
        for flag, count in [("1", 1), ("0", 0)]:
            stop = threading.Event()
            health = {}
            polls = 0

            def handle(method, params, stop=stop):
                nonlocal polls
                if method == "getUpdates":
                    polls += 1
                    if polls == 3:
                        stop.set()
                    return []
                return {
                    "message_id": 10,
                    "reply_markup": params["reply_markup"],
                    "rich_message": {"blocks": []},
                }

            tg.reset_mock()
            tg.side_effect = handle
            with (
                patch.dict("os.environ", {"TREFA_OPEN_MENU_ONCE": flag}),
                patch.dict(
                    live_ui.services.KEYS,
                    {"TELEGRAM_OWNER": "42", "TELEGRAM_TOKEN": "999:example"},
                ),
            ):
                live_ui.poll(self.db, stop, health)
            sends = [c for c in tg.call_args_list if c.args[0] != "getUpdates"]
            self.assertEqual(len(sends), count)
            if count:
                self.assertEqual(sends[0].args[1]["chat_id"], "42")
                self.assertEqual(health["menu_once"], "tables")

    def test_restart_no_spending(self):
        with tempfile.TemporaryDirectory() as td:
            a = live.Live(Path(td) / "test.db")
            a.set("farm", True)
            a.set("delivery", True)
            a.set("rate", 640)
            a.ingest([paid()])
            a.update_order("A123", pending=1)
            a.db.close()
            b = live.Live(Path(td) / "test.db")
            self.assertFalse(b.config()["farm"] or b.config()["delivery"])
            self.assertEqual(b.config()["rate"], 640)
            self.assertEqual(b.order("A123")["stage"], "review")
            b.db.close()


class DataTests(TestCase):
    def test_parse(self):
        row = """<h1>Мои продажи</h1><a class="tc-item info"><div class="tc-date-time">Сегодня, 14:01</div>
            <div class="tc-order">#ABCD</div><div class="order-desc"><div>10 000 кредитов</div>
            <div class="text-muted">Дурак Онлайн, Кредиты</div></div><div class="media-user-name">
            <span data-href="https://funpay.com/users/1234/">buyer</span></div>
            <div class="tc-status">Оплачен</div><div class="tc-price">5.20 <span>₽</span></div></a>"""
        p = m.Trade()
        p.feed(row + row.replace("Дурак", "Другая игра"))
        orders = list(p.sales(live.now()))
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["amount"], 10000)
        self.assertEqual(orders[0]["uid"], "1234")
        self.assertEqual(orders[0]["kopecks"], 520)
        self.assertEqual(orders[0]["state"], "paid")

    def test_drafts(self):
        for n in m.LOTS:
            draft = m.draft(n, live.DEFAULTS)
            self.assertFalse(draft["active"])
            self.assertEqual(draft["node_id"], 1337)
            self.assertEqual(m.quantity(draft["fields[summary][ru]"]), n)
        self.assertEqual(m.draft(1000000, live.DEFAULTS)["price"], "520.00")
        self.assertEqual(m.quantity("10К, 25К"), 0)
        self.assertIsNone(m.money("60 USD"))
        self.assertEqual(m.money("1 243,05 ₽"), 124305)

    def test_private_flow(self):
        o = {"stage": "room", "wallet": 250}
        self.assertIsNone(m.reply(o, "500 | 123"))
        self.assertIsNone(m.reply(o, "100 | x_token"))
        self.assertEqual(m.reply(o, "100 | 0535")[0]["pin"], "0535")

    def test_visible_stakes(self):
        row = {"name": "Fox", "stake": 100, "players": "1/2", "deck": "36", "y": 508}
        for other in [
            [],
            [dict(row, name="Other")],
            [dict(row, stake=500)],
            [dict(row, deck="24")],
        ]:
            self.assertIsNone(turns.stable_row([row], other, live.DEFAULTS, 120, set()))
        self.assertIsNone(turns.stable_row([row], [row], live.DEFAULTS, 120, {"fox"}))
        self.assertIsNone(
            turns.stable_row([row], [row], dict(live.DEFAULTS, reserve=100), 120, set())
        )
        self.assertEqual(turns.stable_row([row], [row], live.DEFAULTS, 120, set()), row)
        self.assertEqual(turns.cash("2,5К"), 2500)
        self.assertIsNone(turns.cash("1000?"))

    def test_no_action_if_unreadable(self):
        self.assertIsNone(turns.turn({"phase": "table", "uncertain": True}))
        self.assertIsNone(
            turns.turn({"phase": "table", "uncertain": False, "action": "wait"})
        )
        state = {
            "phase": "table",
            "uncertain": False,
            "action": "take",
            "moves": [{"kind": "cover", "target": "6H", "cards": ["9H", "7C"]}],
            "trump": "C",
            "centers": {"9H": [38, 1900]},
            "targets": {"6H": [590, 1010]},
        }
        self.assertEqual(turns.turn(state), (38, 1900, 590, 1010))

    def test_winner(self):
        words = [
            {"x": i * 200, "y": 50, "w": 120, "h": 31, "s": s}
            for i, s in enumerate(["Sam", "Зачислено", "+900"])
        ]
        self.assertEqual(turns.net_winnings(words, "Sam"), 900)
        self.assertIsNone(turns.net_winnings(words, "Other"))
        self.assertIsNone(turns.net_winnings(words[:1], "Sam"))
