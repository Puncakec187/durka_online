"""Verify capture pacing, transport isolation and OCR reuse without a phone."""

import io
import time
from http.client import RemoteDisconnected
from unittest import TestCase
from unittest.mock import MagicMock, Mock, call, patch

from PIL import Image

import farm_once
import live_phone
import live_turns
import phone_link
import vsphone

URL = "https://preview.armcloud.net/frame?id=one"


def response(data, status=200, *, closed=False):
    reply = MagicMock(status=status, length=len(data), will_close=closed)
    reply.__enter__.return_value = reply
    reply.read.return_value = data
    return reply


class PreviewTests(TestCase):
    def setUp(self):
        self.channel = vsphone.PreviewChannel()
        self.addCleanup(self.channel.close)
        https = patch("vsphone.HTTPSConnection")
        proxy = patch("vsphone.urllib.request.getproxies", return_value={})
        self.addCleanup(https.stop)
        self.addCleanup(proxy.stop)
        self.start = https.start()
        self.proxy = proxy.start()

    def fetch(self, url=URL):
        return vsphone.download(url, channel=self.channel)

    def test_empty_or_truncated_preview_reacquires_without_touch(self):
        for data in (b"", b"\xff\xd8\xff\xe0\x00\x10JFIF"):
            controller = vsphone.Controller(Mock(), Mock())
            session = {
                "code": "local",
                "preview": URL,
                "preview_until": time.time() + 60,
            }
            with (
                patch.object(vsphone, "download", return_value=data),
                self.assertRaises(vsphone.Temporary),
            ):
                controller.frame(session, local=True)
            self.assertNotIn("preview", session)
            self.assertNotIn("frame", session)
            controller.request.assert_not_called()
        for data in (b"<html>", b"\xff\xd8\xff\xd9"):
            with self.assertRaises(vsphone.PhoneError) as exc:
                vsphone.image_info(data)
            self.assertNotIsInstance(exc.exception, vsphone.Temporary)

    def test_two_independent_gets_on_one_proxy_tunnel(self):
        self.proxy.return_value = {"https": "http://localhost:8123"}
        conn = self.start.return_value
        conn.getresponse.side_effect = [response(b"old"), response(b"new")]
        with patch("vsphone.urllib.request.proxy_bypass", return_value=False):
            self.assertEqual(self.fetch(), b"old")
            self.assertEqual(self.fetch(URL.replace("one", "two")), b"new")
        self.start.assert_called_once_with("localhost", 8123, timeout=6)
        conn.set_tunnel.assert_called_once_with("preview.armcloud.net", 443)
        self.assertEqual(
            [c.args for c in conn.request.call_args_list],
            [("GET", "/frame?id=one"), ("GET", "/frame?id=two")],
        )
        for request in conn.request.call_args_list:
            self.assertEqual(
                {k.lower(): v for k, v in request.kwargs["headers"].items()},
                {"cache-control": "no-cache"},
            )

    def test_switch_host_expire_and_server_close(self):
        conns = [Mock() for _ in range(4)]
        for i, conn in enumerate(conns):
            conn.getresponse.return_value = response(bytes([i]), closed=i == 2)
        self.start.side_effect = conns
        self.fetch()
        other = URL.replace("armcloud.net", "vsphone.com")
        self.fetch(other)
        self.channel.last -= 20
        self.fetch(other)
        self.fetch(other)
        for conn in conns[:3]:
            conn.close.assert_called_once()
        self.assertIs(self.channel.conn, conns[3])

    @patch("vsphone.time.sleep")
    def test_one_reconnect_for_dropped_preview_only(self, sleep):
        first, second = Mock(), Mock()
        self.start.side_effect = [first, second]
        first.getresponse.side_effect = [response(b"a"), RemoteDisconnected()]
        second.getresponse.return_value = response(b"b")
        self.assertEqual(self.fetch(), b"a")
        self.assertEqual(self.fetch(), b"b")
        first.close.assert_called_once()
        sleep.assert_called_once()
        self.assertEqual(second.request.call_args.args[0], "GET")
        second.getresponse.side_effect = TimeoutError()
        with self.assertRaises(vsphone.Temporary):
            self.fetch()
        self.assertIsNone(self.channel.conn)
        self.assertEqual(self.start.call_count, 2)

    def test_refuse_redirect_partial_overflow_and_unknown_host(self):
        with self.assertRaises(vsphone.PhoneError):
            self.fetch("https://example.org")
        self.start.assert_not_called()
        short = response(b"x")
        short.length = 5
        with patch("vsphone.MAX_FRAME", 4):
            for bad in [
                response(b"", 302),
                response(b"", 503),
                short,
                response(b"12345"),
            ]:
                self.start.return_value.getresponse.return_value = bad
                with self.assertRaises(vsphone.PhoneError):
                    self.fetch()
                self.assertIsNone(self.channel.conn)
        self.assertEqual(self.start.call_count, 4)

    def test_authenticated_proxy_uses_standard_opener(self):
        self.proxy.return_value = {"https": "http://user:pw@localhost:3128"}
        with (
            patch("vsphone.urllib.request.proxy_bypass", return_value=False),
            patch("vsphone.urllib.request.build_opener") as opener,
        ):
            opener.return_value.open.return_value = io.BytesIO(b"ok")
            self.assertEqual(self.fetch(), b"ok")
        self.start.assert_not_called()


class TimingTests(TestCase):
    @patch("vsphone.time.sleep")
    def test_only_wait_for_remaining_interval(self, sleep):
        with patch("vsphone.time.monotonic", return_value=100):
            vsphone.wait_for_frame(99)
            sleep.assert_not_called()
            vsphone.wait_for_frame(99.75)
            self.assertAlmostEqual(sleep.call_args.args[0], 0.39)

    @patch("vsphone.time.monotonic", return_value=100)
    def test_local_decode_same_result_as_public_api_with_fresh_receipt(self, _):
        buf = io.BytesIO()
        Image.new("RGB", (1080, 2220), "white").save(buf, "JPEG")
        ctl = vsphone.Controller(Mock(), Mock())
        session = {"code": "local", "preview": URL, "preview_until": time.time() + 60}
        with patch("vsphone.download", return_value=buf.getvalue()) as get:
            with patch("vsphone.base64") as encoder:
                local = ctl.frame(session, local=True)
                encoder.b64encode.assert_not_called()
            with self.assertRaises(vsphone.Temporary):
                ctl.frame(session)
            session["last_capture"] -= 1
            public = ctl.frame(session)
        self.assertEqual(local["image"].mode, "RGB")
        self.assertTrue(public["image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(local["game"], public["game"])
        self.assertNotEqual(local["frame"], public["frame"])
        self.assertEqual(session["frame"][0], public["frame"])
        self.assertEqual(get.call_count, 2)

    @patch("vsphone.time.sleep")
    def test_slow_download_does_not_add_another_pause(self, sleep):
        port = object.__new__(live_phone.Port)
        port.db = Mock(refs={1: "a"})
        port.pid, port.code = 1, "a"
        port.last = time.monotonic()
        port.s = {"last_capture": port.last - 1}
        port.control = Mock()
        port.control.frame.return_value = {
            "width": 1080,
            "height": 2220,
            "image": None,
            "game": {"phase": "table"},
        }
        port._capture()
        sleep.assert_not_called()
        port.control.frame.assert_called_once_with(port.s, local=True)

    @patch("phone_link.time.sleep")
    def test_early_status_check_does_not_speed_up_all_polls(self, sleep):
        link = phone_link.Link(lambda: True, Mock())
        query = Mock(side_effect=[{"pending": True}, {"pending": False, "done": True}])
        link.wait_task(query, 0.65, first=0.32)
        self.assertEqual(sleep.call_args_list, [call(0.32), call(0.65)])

    @patch("farm_once.landmarks", side_effect=AssertionError)
    def test_same_frame_is_not_scanned_twice(self, _):
        self.assertIsNone(farm_once.move({}, None, scan=(True, "wait", None)))


class OCRTests(TestCase):
    @patch("live_turns._start_ocr")
    def test_reuse_process_but_never_words(self, start):
        worker = live_turns._OCRWorker()
        self.addCleanup(worker.close)
        proc = MagicMock()
        proc.poll.return_value = None
        proc.stdout = io.BytesIO(b'[{"s":"100"}]\r\n[]\r\ninvalid\r\n')
        start.return_value = proc
        self.assertEqual(worker.read(b"ru1\r\n"), [{"s": "100"}])
        self.assertEqual(worker.read(b"ru2\r\n"), [])
        with self.assertRaises(ValueError):
            worker.read(b"ru3\r\n")
        self.assertIsNone(worker.proc)
        proc.kill.assert_called_once()
        start.assert_called_once()
        self.assertEqual(proc.stdin.write.call_count, 3)
