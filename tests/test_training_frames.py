"""Private native frame collection. Local byte fixtures only."""

import hashlib
import io
import json
import tempfile
import time
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

import live
import live_phone
import vsphone
from PIL import Image
from test_frame_recovery import photo

import training_frames as tf


def encode(image, fmt="JPEG"):
    buf = io.BytesIO()
    image.save(buf, fmt, quality=95)
    return buf.getvalue()


class TrainingCapture(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = tf.arm(self.root, "test")
        self.dest = self.root / cfg["folder"]
        self.capture = tf.Capture(self.root, "test")
        self.addCleanup(self.capture.close)
        self.phone = {
            "id": 1,
            "job": "farm",
            "oid": "",
            "guard": 0,
            "enabled": 1,
            "started": 123,
        }
        self.source = encode(photo().resize((720, 1480)))
        self.game = {
            "phase": "table",
            "action": "take",
            "hand": [],
            "uncertain": True,
            "report": "PRIVATE",
            "nick": "PRIVATE",
            "url": "PRIVATE",
        }

    def offer(self, **changes):
        self.capture.offer(
            dict(self.phone, **changes), "playing", self.source, self.game, {"7D", "AS"}
        )

    def rows(self):
        self.capture.queue.join()
        return list(self.dest.glob("p*-*/*.json"))

    def test_native_bytes_large_or_unreadable_hand_and_sessions(self):
        self.offer()
        self.game["hand"] = ["7H"] * 15
        self.offer(id=4)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        for f in rows:
            self.assertNotIn("PRIVATE", f.read_text())
            rec = json.loads(f.read_text())
            self.assertEqual((rec["width"], rec["height"]), (720, 1480))
            self.assertEqual(rec["expected"], ["7D", "AS"])
            self.assertEqual((f.parent / rec["image"]).read_bytes(), self.source)
            self.assertEqual(rec["sha256"], hashlib.sha256(self.source).hexdigest())
            self.assertEqual(len(rec["hand"]), 0 if rec["phone"] == 1 else 15)

    def test_no_other_screens_or_orders(self):
        for args in (
            {"job": ""},
            {"oid": "1"},
            {"job": "order"},
            {"guard": 1},
            {"enabled": 0},
            {"started": 0},
        ):
            self.offer(**args)
        for phase in ("profile", "setup", "private", "open", "registration", "auth"):
            self.capture.offer(
                self.phone, "playing", self.source, dict(self.game, phase=phase)
            )
        self.capture.offer(
            self.phone, "playing", self.source, dict(self.game, action="ready")
        )
        self.capture.offer(
            self.phone, "await_deal", self.source, dict(self.game, action="wait")
        )
        self.capture.offer(self.phone, "idle", self.source, self.game)
        self.capture.offer(
            self.phone,
            "playing",
            encode(Image.new("RGB", (720, 1280), "white")),
            {"phase": "unknown"},
        )
        self.assertEqual(self.rows(), [])

    def test_failed_ocr_at_table(self):
        self.capture.offer(
            self.phone, "playing", encode(photo(), "PNG"), {"phase": "unknown"}
        )
        self.assertEqual(len(self.rows()), 1)

    def test_continue_legacy_batch_beyond_ten_games_after_restart(self):
        cfg = tf.settings(self.root)
        cfg.pop("started_ns")
        cfg["until"] = int(time.time()) + 7 * 86400
        tf.write_json(self.root / "batch.json", cfg)
        for i in range(10):
            self.offer(started=1000 + i)
        original = set(self.rows())
        self.assertEqual(len(original), 10)
        self.capture.close()
        self.capture = tf.Capture(self.root, "test")
        self.addCleanup(self.capture.close)
        future = cfg["until"] + 86400
        with (
            patch.object(tf.time, "time", return_value=future),
            patch.object(tf.time, "time_ns", return_value=future * 10**9),
        ):
            for i in range(20):
                self.offer(id=3, started=2000 + i)
            actual = set(self.rows())
        self.assertTrue(original < actual)
        self.assertEqual(len({f.parent for f in actual}), 30)
        self.assertEqual(tf.settings(self.root)["folder"], self.dest.name)

    def test_stopped_batch_stays_off_and_old_frames_do_not_cross_batches(self):
        self.offer()
        self.assertEqual(len(self.rows()), 1)
        tf.disarm(self.root)
        old = time.time_ns()
        self.offer()
        self.assertEqual(len(self.rows()), 1)
        new = tf.arm(self.root, "test")
        self.assertNotIn("until", new)
        self.dest = self.root / new["folder"]
        with patch.object(tf.time, "time_ns", return_value=old - 1):
            self.offer()
        self.assertFalse(self.rows())
        self.offer()
        self.assertEqual(len(self.rows()), 1)

    def test_free_space_reserve_and_error_recovery(self):
        self.offer()
        self.assertEqual(len(self.rows()), 1)
        with patch.object(
            tf.shutil, "disk_usage", return_value=Mock(free=tf.FREE_RESERVE)
        ):
            self.offer()
            self.assertEqual(len(self.rows()), 1)
            self.assertEqual(self.capture.counters["low_space"], 1)
        self.offer()
        self.assertEqual(len(self.rows()), 2)
        with patch.object(tf.shutil, "disk_usage", side_effect=OSError):
            self.offer()
            self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.capture.counters["errors"], 1)
        self.offer()
        self.assertEqual(len(self.rows()), 3)
        tf.disarm(self.root)
        self.offer()
        self.assertEqual(len(self.rows()), 3)

    def test_one_download_no_receipt_changes_and_no_browser_capture(self):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        db.training_frames = self.capture
        code = "temporary-test"
        db.sql(
            "INSERT INTO phones(id,key,online,enabled,job,started,stake,phase) VALUES(?,?,1,1,'farm',123,100,'table')",
            (1, live.identifier(code)),
        )
        db.refs[1] = code
        port = live_phone.Port(db, 1, code)
        port.phase = "playing"
        port.s.update(preview="stub", preview_until=time.time() + 60)
        with patch.object(vsphone, "download", return_value=self.source) as download:
            f, im, _g = port._capture()
            self.assertEqual(im.size, (1080, 2220))
            self.assertEqual(set(f), {"frame", "game", "width", "height"})
            download.assert_called_once()
            self.assertEqual(len(self.rows()), 1)
            port.s.pop("last_capture", None)
            port.control.frame(port.s, local=False)
            self.assertEqual(len(self.rows()), 1)
            port.s.pop("last_capture", None)
            db.training_frames.offer = Mock(side_effect=OSError)
            port._capture()
            db.training_frames.offer.assert_called_once()
