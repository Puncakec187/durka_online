import hashlib
import json
import re
import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import services
import tg_panel
from app import ask_vsphone, handler


class Services(unittest.TestCase):
    @patch.dict(services.KEYS, {}, clear=True)
    @patch("builtins.print")
    @patch("accounts.getpass", side_effect=["test-ak", "test-sk"])
    @patch("services.vs_request", return_value={"configs": []})
    def test_vsphone_login_only_catalog(self, call, prompt, output):
        self.assertTrue(ask_vsphone())
        call.assert_called_once_with("getCloudGoodList")
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(services.connected(), {"vs": True, "funpay": False, "telegram": False})
        self.assertNotIn("test-sk", str(output.call_args_list))

    @patch.dict(services.KEYS, {}, clear=True)
    @patch("builtins.print")
    @patch("accounts.getpass", side_effect=["test-ak", "bad-sk", ""])
    @patch("services.vs_request", side_effect=services.ExternalError("2019"))
    def test_vsphone_rejected_key(self, call, prompt, output):
        self.assertFalse(ask_vsphone())
        call.assert_called_once_with("getCloudGoodList")
        self.assertEqual(services.KEYS, {})
        self.assertNotIn("bad-sk", str(output.call_args_list))

    def test_api_signature(self):
        path = "/vsphone/api/padApi/userPadList"
        h = services.signed("local", "test", path, b"{}", 1747555200)
        ref = hashlib.sha256(b"local1747555200/vsphone/api/padApi/userPadList{}").hexdigest()
        self.assertEqual(h["X-Sign"], ref)
        self.assertNotIn("local", str(h))

    def test_catalog(self):
        result = services.catalog(
            {
                "configs": [
                    {
                        "configName": "V08",
                        "androidVersion": 13,
                        "countryList": [
                            {"armCountryCode": "DE", "sellOutFlag": False},
                            {"armCountryCode": "SG", "sellOutFlag": True},
                        ],
                        "goodTimes": [
                            {"goodTime": 43200, "goodPrice": 499, "id": 14},
                            {"goodTime": 1440, "goodPrice": 99, "id": 15},
                        ],
                    }
                ]
            }
        )
        self.assertEqual(result[1]["regions"], ["DE"])
        self.assertEqual(result[1]["price"], 499)
        self.assertEqual(result[0]["minutes"], 1440)

    def test_devices_minimum_data(self):
        result = services.phones(
            [
                {
                    "padName": "one",
                    "padCode": "AC1234567",
                    "deviceIp": "1.2.3.4",
                    "cvmStatus": 100,
                    "screenshotLink": "not public",
                }
            ]
        )
        self.assertEqual(set(result[0]), {"name", "code", "status", "expires"})
        self.assertEqual(result[0]["code"], "…4567")

    @patch.dict(services.KEYS, VSPHONE_KEY="test", VSPHONE_SECRET="no-access")
    @patch("services.fetch", return_value='{"code":200,"data":[]}')
    def test_readonly(self, fetch):
        with self.assertRaises(services.ExternalError):
            services.vs_request("createMoneyOrder")
        fetch.assert_not_called()
        services.vs_request("getCloudGoodList")
        self.assertIsNone(fetch.call_args.args[2])
        services.vs_request("userPadList")
        self.assertEqual(fetch.call_args.args[2], b"{}")
        self.assertEqual(
            fetch.call_args.args[0], "https://api.vsphone.com/vsphone/api/padApi/userPadList"
        )

    def test_sales(self):
        data = """<h1 class="page-header">Мои продажи</h1>
          <a class="tc-item info"><div class="tc-order">#AB123</div>
          <div class="order-desc"><div>Первый лот</div></div><div class="tc-price">30 ₽</div></a>"""
        self.assertEqual(
            services.Sales().parse(data),
            [{"id": "#AB123", "title": "Первый лот", "price": "30 ₽", "state": "оплачен"}],
        )
        with self.assertRaises(services.ExternalError):
            services.Sales().parse("<h1>Пожалуйста, войдите</h1>")

    def test_owner_guard(self):
        store = Mock()
        store.snapshot.return_value = {
            "settings": {"running": False},
            "devices": [],
            "stats": {"pending": 0, "sent": 0},
        }
        data = {"from": {"id": 12}, "chat": {"id": 12, "type": "private"}, "text": "/pause"}
        self.assertIsNone(tg_panel.command_route(store, data, "14"))
        self.assertIsNone(
            tg_panel.command_route(store, dict(data, chat={"id": 12, "type": "group"}), "12")
        )
        store.control.assert_not_called()
        self.assertEqual(tg_panel.command_route(store, data, "12"), "menu")
        store.control.assert_called_once_with("running", {"enabled": False})

    def test_redirect_refused(self):
        with self.assertRaises(services.ExternalError):
            services.NoRedirect().redirect_request(
                None, None, 302, "", None, "https://invalid.local"
            )

    def test_telegram_errors(self):
        with (
            patch.dict(services.KEYS, TELEGRAM_TOKEN="123:abc"),
            patch("services.fetch", return_value='{"ok":false}'),
            self.assertRaises(services.ExternalError),
        ):
            services.tg_call("sendMessage", {})


class LocalHTTP(unittest.TestCase):
    def setUp(self):
        self.store = Mock()
        self.store.snapshot.return_value = {"foo": 1}
        self.h = handler(self.store, {})

    def request(
        self, path, token=None, host="127.0.0.1:8765", origin="http://127.0.0.1:8765", body=None
    ):
        headers = ["Host: " + host, "Origin: " + origin, "Connection: close"]
        if token:
            headers.append("X-Trefa: " + token)
        method = "GET" if body is None else "POST"
        data = json.dumps(body).encode() if body is not None else b""
        headers.extend(["Content-Type: application/json", f"Content-Length: {len(data)}"])
        req = (f"{method} {path} HTTP/1.1\r\n" + "\r\n".join(headers) + "\r\n\r\n").encode() + data
        output = BytesIO()
        sock = SimpleNamespace(makefile=lambda *_: BytesIO(req), sendall=output.write)
        self.h(sock, ("127.0.0.1", 1000), SimpleNamespace(server_port=8765))
        meta, payload = output.getvalue().split(b"\r\n\r\n", 1)
        return int(meta.split()[1]), payload

    def test_host_token_and_origin(self):
        self.assertEqual(self.request("/", host="other.local")[0], 403)
        self.assertEqual(self.request("/api/state")[0], 403)
        status, html = self.request("/")
        self.assertEqual(status, 200)
        token = re.search('name="trefa" content="(.+?)"', html.decode())[1]
        self.assertEqual(self.request("/api/state", token)[0], 200)
        self.assertEqual(
            self.request("/api/control", token, origin="https://invalid.local", body={})[0], 403
        )
        self.store.control.assert_not_called()
        self.assertEqual(
            self.request("/api/control", token, body={"action": "running", "enabled": True})[0], 200
        )
        self.store.control.assert_called_once()
        self.assertEqual(self.request("/api/purchase", token, body={})[0], 404)
        self.assertEqual(self.request("/../app.py", token)[0], 404)

    def test_static(self):
        for path in ("/", "/mark.svg", "/style.css", "/view.js"):
            self.assertEqual(self.request(path)[0], 200)
