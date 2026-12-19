import json
import re
import struct
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import patch

import app
import services
import vsphone

PAD = "TEST-PAD-0001"
WEB = "https://preview.armcloud.net/frame?signature=do-not-return"
FRAME = b"\xff\xd8\xff\xc0" + struct.pack(">HBHH", 7, 8, 2220, 1080) + b"\xff\xd9"


class TimeAndImages(unittest.TestCase):
    def test_local_routes(self):
        with (
            patch(
                "services.vs_request",
                return_value=[
                    {"padCode": PAD, "cvmStatus": 100, "signExpirationTime": 1798059593000}
                ],
            ),
            ThreadingHTTPServer(("127.0.0.1", 0), app.handler(None, {})) as server,
        ):
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            base = "http://127.0.0.1:" + str(server.server_port)
            try:
                with client.open(base + "/", timeout=3) as r:
                    token = re.search('name="trefa" content="(.+?)"', r.read().decode())[1]
                with client.open(base + "/phone.js", timeout=3) as r:
                    self.assertIn(b"openPhone", r.read())

                def call(endpoint, data):
                    req = urllib.request.Request(
                        base + "/api/" + endpoint,
                        json.dumps(data).encode(),
                        {"Content-Type": "application/json", "X-Trefa": token},
                    )
                    with client.open(req, timeout=3) as r:
                        return json.loads(r.read())

                rows = call("phones", {})
                self.assertEqual(rows[0]["expires"], "23.12.2026 23:59:53 МСК")
                self.assertNotIn(PAD, json.dumps(rows))
                self.assertTrue(call("shutdown", {"confirm": True})["ok"])
                t.join(3)
                self.assertFalse(t.is_alive())
            finally:
                server.shutdown()

    def test_expiry(self):
        for value in [
            1798059593000,
            "1798059593",
            "2026-12-23T20:59:53Z",
            "2026-12-23T22:59:53+02:00",
        ]:
            self.assertEqual(
                vsphone.expiry({"signExpirationTime": value}), "23.12.2026 23:59:53 МСК"
            )
        self.assertEqual(
            vsphone.expiry(
                {
                    "signExpirationTime": "2026-12-23 20:59:53",
                    "signExpirationTimeTamp": 1798059593000,
                }
            ),
            "23.12.2026 23:59:53 МСК",
        )
        self.assertEqual(vsphone.expiry({"signExpirationTime": "not-date"}), "—")
        self.assertEqual(vsphone.expiry({}), "—")

    @patch(
        "services.vs_request",
        return_value=[{"padCode": PAD, "cvmStatus": 100, "signExpirationTime": "1798059593000"}],
    )
    def test_telegram_date(self, request):
        text = services.check_service("vs")
        self.assertIn("23.12.2026 23:59:53 МСК", text)
        self.assertNotIn(PAD, text)

    def test_frame_input(self):
        self.assertEqual(vsphone.image_info(FRAME), ("jpeg", 1080, 2220))
        png = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + struct.pack(">II", 300, 240)
        self.assertEqual(vsphone.image_info(png), ("png", 300, 240))
        for data in (b"<html>", b"\xff\xd8", png[:16] + struct.pack(">II", 9000, 9000)):
            with self.assertRaises(vsphone.PhoneError):
                vsphone.image_info(data)

    @patch("vsphone.urllib.request.build_opener")
    def test_preview_urls(self, opener):
        for url in (
            "http://preview.armcloud.net/x",
            "https://armcloud.net.invalid/x",
            "https://127.0.0.1/",
            "https://bad@armcloud.net/",
            "https://foo.armcloud.net:8080/",
            "file:///test",
        ):
            with self.assertRaises(vsphone.PhoneError):
                vsphone.download(url)
        opener.assert_not_called()

    @patch.dict(services.KEYS, VSPHONE_KEY="ak", VSPHONE_SECRET="sk")
    @patch("services.fetch", return_value='{"code":200,"data":[]}')
    def test_signed_request(self, fetch):
        for op in ("replacePad", "createMoneyOrder", "asyncCmd", "adb", "switchRoot", "installApp"):
            with self.assertRaises(services.ExternalError):
                services.vs_request(op, {})
        fetch.assert_not_called()
        services.vs_request("simulateTouch", {"padCodes": [PAD], "positions": []})
        url, headers, body = fetch.call_args.args
        path = "/vsphone/api/padApi/simulateTouch"
        self.assertEqual(url, "https://api.vsphone.com" + path)
        self.assertEqual(headers, services.signed("sk", "ak", path, body, headers["X-Timestamp"]))


class PhoneControls(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.devices = [{"padCode": PAD, "cvmStatus": 100, "signExpirationTime": 1798059593000}]
        self.status = 3
        self.c = vsphone.Controller(self.request, services.phones)
        self.rows = self.c.handle("phones", {})
        self.p = {"ref": self.rows[0]["ref"]}
        p = patch("vsphone.download", return_value=FRAME)
        p.start()
        self.addCleanup(p.stop)

    def request(self, method, params=None):
        self.calls.append((method, params))
        if method == "userPadList":
            return self.devices
        if method == "getLongGenerateUrl":
            return [
                {
                    "padCode": PAD,
                    "url": WEB,
                    "success": True,
                    "expireAt": int(time.time() + 60) * 1000,
                }
            ]
        if method == "listInstalledApp":
            return [{"padCode": PAD, "apps": []}]
        if method == "getListInstalledApp":
            return [{"appName": "Example", "packageName": "com.example.android"}]
        if method in ("simulateTouch", "startApp", "stopApp"):
            return [{"padCode": PAD, "taskId": 11}, {"padCode": PAD, "taskId": "12"}]
        if method == "padTaskDetail":
            return [
                {"padCode": PAD, "taskId": i, "taskStatus": self.status} for i in params["taskIds"]
            ]
        self.fail(method)

    def payload(self):
        view = self.c.handle("frame", self.p)
        self.assertNotIn(WEB, json.dumps(view))
        self.assertNotIn(PAD, json.dumps(self.rows))
        return dict(self.p, frame=view["frame"], confirm=True, action="tap", x=5, y=6)

    def test_tap_and_status(self):
        p = self.payload()
        result = self.c.handle("action", dict(p, padCode="wrong", padCodes=["wrong"], width=1))
        self.assertTrue(result["pending"])
        op, params = self.calls[-1]
        self.assertEqual(op, "simulateTouch")
        self.assertEqual(params["padCodes"], [PAD])
        self.assertEqual((params["width"], params["height"]), (1080, 2220))
        self.assertEqual([a["actionType"] for a in params["positions"]], [0, 1])
        self.status = 2
        self.assertTrue(self.c.handle("task", self.p)["pending"])
        self.assertEqual(self.calls[-1][1], {"taskIds": [11, 12]})
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("action", p)
        self.status = 3
        self.assertTrue(self.c.handle("task", self.p)["done"])
        self.c.last_action = -100
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("action", p)
        self.assertEqual(sum(m == "simulateTouch" for m, _ in self.calls), 1)

    def test_untrusted_or_stale(self):
        p = self.payload()
        for change in (
            {"ref": "bad"},
            {"confirm": False},
            {"frame": "bad"},
            {"x": 1080},
            {"y": 2220},
            {"x": True},
            {"action": "replacePad"},
            {"action": "start", "package": "not.installed"},
        ):
            with self.assertRaises(vsphone.PhoneError):
                self.c.handle("action", {**p, **change})
        with (
            patch("vsphone.time.monotonic", return_value=time.monotonic() + 46),
            self.assertRaises(vsphone.PhoneError),
        ):
            self.c.handle("action", p)
        self.assertEqual(len(self.calls), 2)

    def test_swipe(self):
        p = dict(self.payload(), action="swipe", endX=200, endY=500)
        self.c.handle("action", p)
        pos = self.calls[-1][1]["positions"]
        self.assertEqual([a["actionType"] for a in pos], [0] + [2] * 10 + [1])
        for event in pos:
            self.assertEqual(event["touchType"], "gesture")
            self.assertEqual((event["pressure"], event["size"]), (0.5, 0.5))
        self.assertEqual((pos[-1]["x"], pos[-1]["y"]), (200, 500))

    def test_android_key_and_failure(self):
        self.c.handle("action", dict(self.payload(), action="home"))
        positions = self.calls[-1][1]["positions"]
        self.assertTrue(all(i["keyCode"] == 3 and i["touchType"] == "keystroke" for i in positions))
        self.status = -1
        self.assertFalse(self.c.handle("task", self.p)["done"])

    def test_stop_needs_confirmation_and_list(self):
        p = dict(self.payload(), action="stop", package="com.example.android")
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("action", dict(p, confirmStop=True))
        self.assertEqual(self.c.handle("apps", self.p)[0]["package"], p["package"])
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("action", p)
        self.c.handle("action", dict(p, confirmStop=True))
        self.assertEqual(self.calls[-1], ("stopApp", {"pkgName": p["package"], "padCodes": [PAD]}))

    def test_lost_device(self):
        p = self.payload()
        self.devices = []
        self.c.handle("phones", {})
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("action", p)

    def test_not_ready(self):
        self.devices[0]["cvmStatus"] = 102
        self.c.handle("phones", {})
        with self.assertRaises(vsphone.PhoneError):
            self.c.handle("frame", self.p)
