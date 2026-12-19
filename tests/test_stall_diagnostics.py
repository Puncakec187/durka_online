"""Temporary stores, real recognition on a synthetic card image, no credentials."""

import io
import json
import tempfile
import zipfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from test_frame_recovery import photo

import live
import live_phone as lp
import stall_diagnostics as sd
import table_view as tv


class Reports(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = live.Live(self.root / "live.sqlite3")
        self.addCleanup(self.db.db.close)
        self.image = photo()
        self.g = tv.read_table(self.image)
        self.g["report"] = "PRIVATE_DIAGNOSTIC_TEXT"
        self.g["nick"] = "PRIVATE_NAME"
        self.g["url"] = "https://example.test/PRIVATE_URL"
        self.port = self.make_port(1)
        self.p = self.db.phone(1)

    def make_port(self, pid):
        code = f"SECRET_DEVICE_{pid}"
        self.db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,job,started,stake,phase)
                  VALUES(?,?,?,1,1,'farm',123,100,'table')""",
            (pid, live.identifier(code), f"…000{pid}"),
        )
        self.db.refs[pid] = code
        port = lp.Port(self.db, pid, code)
        port.phase = "playing"
        port.act = Mock()
        return port

    def files(self):
        return list((self.root / "diagnostics").glob("*.zip"))

    def read_report(self, path):
        with zipfile.ZipFile(path) as z:
            self.assertIsNone(z.testzip())
            data = z.read("report.json")
            for secret in (b"SECRET_", b"PRIVATE_", b"https:", b"suffix"):
                self.assertNotIn(secret, data)
            return json.loads(data)

    def test_from_block_to_recovery_timing_masks_and_no_network(self):
        port = self.port
        g = self.g
        with patch.object(lp.time, "monotonic", return_value=100) as clock:
            with patch.object(tv, "recover_frame", return_value=g):
                port.capture = Mock(return_value=({"game": g}, self.image, g))
                port.read()
            for t in (100, 103.9):
                clock.return_value = t
                port.play({}, self.image, g, self.p)
            self.assertFalse(self.files())
            clock.return_value = 104.5
            port.play({}, self.image, g, self.p)
            (path,) = self.files()
            report = self.read_report(path)
            self.assertEqual(report["seconds"], 4.5)
            self.assertEqual(report["game_started"], 123)
            self.assertEqual(report["previous"][-1]["state"]["hand"], g["hand"])
            self.assertEqual(report["outcome"], "waiting")
            scans = report["samples"][0]["scans"]
            self.assertEqual(set(scans), {"primary", "linear", "lanczos"})
            self.assertTrue(scans["primary"]["geometry"]["outlines"])
            with zipfile.ZipFile(path) as z:
                self.assertEqual(set(z.namelist()), {"report.json", "cards-1.png"})
                im = Image.open(io.BytesIO(z.read("cards-1.png")))
                self.assertEqual(im.size, (486, 899))
                self.assertEqual(
                    im.crop((0, 0, 486, 160)).getcolors(), [(486 * 160, (22, 40, 56))]
                )
                self.assertFalse(im.info)
            for t in (106, 113, 124):
                clock.return_value = t
                port.play({}, self.image, g, self.p)
            clock.return_value = 137.25
            port.play({}, None, {**g, "action": "wait", "issue": "wait"}, self.p)
            report = self.read_report(path)
            self.assertEqual(report["seconds"], 37.25)
            self.assertEqual(report["outcome"], "wait")
            self.assertEqual(len(report["samples"]), 2)
            self.assertEqual(len(self.db.sql("SELECT * FROM logs")), 1)
            self.assertEqual(self.db.notifications, [])
            self.assertEqual(port.capture.call_count, 1)
            port.act.assert_not_called()

    def test_two_devices_and_bounded_rotation(self):
        second = self.make_port(4)
        with patch.object(sd, "SLOTS", 2):
            for port in (self.port, second):
                for i in range(4):
                    d = port._diagnostics
                    d.blocked(self.db.phone(port.pid), self.g, None, 1, 6, "duplicate")
                    d.finish("done")
        self.assertEqual(len(self.files()), 4)
        self.assertEqual(
            {self.read_report(path)["phone"] for path in self.files()}, {1, 2}
        )

    def test_no_folder_for_profile_wait_or_delivery(self):
        for g, p in (
            ({"phase": "profile"}, self.p),
            ({**self.g, "action": "wait", "issue": "wait"}, self.p),
            (self.g, {**self.p, "job": "delivery"}),
        ):
            for _ in range(2):
                self.port._blocked(g, p, None)
        self.assertFalse(self.files())

    def test_bad_image_still_writes_metadata(self):
        d = self.port._diagnostics
        with patch.object(tv, "read_table", side_effect=ValueError("PRIVATE_MESSAGE")):
            d.blocked(self.p, self.g, self.image, 1, 5, "hand")
        sample = self.read_report(self.files()[0])["samples"][0]
        self.assertEqual(sample["scan_error"], "ValueError")

    def test_disk_failure_cannot_stop_turn_and_is_logged_once(self):
        with (
            patch.object(sd.Recorder, "_save", side_effect=OSError("PRIVATE_MESSAGE")),
            patch.object(lp.time, "monotonic") as clock,
        ):
            for t in (100, 105, 116):
                clock.return_value = t
                self.port.play({}, None, self.g, self.p)
            self.port._clear_stall("move_confirmed")
        rows = self.db.sql("select note from logs")
        self.assertEqual(sum("OSError" in x["note"] for x in rows), 1)
        self.assertNotIn("PRIVATE_", str(rows))
        self.assertIsNone(self.port._read_stall)
