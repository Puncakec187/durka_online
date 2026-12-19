import base64
import io
import sqlite3
from contextlib import closing
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import farm_once as f
import live
import table_view as tv


class SingleGameTest(TestCase):
    def driver(self):
        obj = object.__new__(f.SingleGame)
        obj.created = True
        obj.ready = True
        obj.dealt = False
        obj.actions = 0
        obj.verify = Mock()
        obj.call = Mock()
        obj.nframes = 0
        obj.started = f.now()
        return obj

    def test_no_second_start(self):
        obj = self.driver()
        with self.assertRaises(f.Stop):
            obj.send({}, (823, 1800), "create")
        with self.assertRaises(f.Stop):
            obj.send({}, (206, 2100), "ready")
        with self.assertRaises(f.Stop):
            obj.send({}, (206, 2100), "play")
        obj.dealt = True
        obj.ready = False
        with self.assertRaises(f.Stop):
            obj.send({}, (206, 2100), "ready")
        with self.assertRaises(f.Stop):
            obj.send({}, (823, 1800), "play")
        obj.call.assert_not_called()

    @patch("farm_once.landmarks", return_value=(True, "ready", None))
    @patch("farm_once.table_view._scan", return_value=[])
    def test_no_rematch(self, scan, landmarks):
        obj = self.driver()
        obj.dealt = True
        obj.frame = Mock(
            return_value=({"game": {"phase": "table", "action": "ready"}}, None)
        )
        obj.loop()
        obj.call.assert_not_called()
        self.assertEqual(obj.frame.call_count, 1)

    def test_reject_higher_stake(self):
        im = Image.new("RGB", (1080, 2220))
        words = [{"x": 785, "y": 183, "w": 114, "h": 68, "s": "250"}]
        self.assertFalse(f.setup_ok(im, {"phase": "setup"}, words))
        self.assertFalse(f.setup_ok(im, {"phase": "profile"}, words))

    def test_profile_tab_needs_neighbours_on_misread(self):
        labels = [
            {"x": x, "y": 2180, "s": s, "w": 160, "h": 34}
            for x, s in [(77, "Поофиль"), (340, "Открытые"), (601, "Приватные")]
        ]
        self.assertFalse(f.profile_tab_visible(labels[:1]))
        self.assertFalse(f.profile_tab_visible(labels[:2]))
        self.assertTrue(f.profile_tab_visible(labels))
        labels[0]["s"] = "Профиль"
        self.assertTrue(f.profile_tab_visible(labels[:1]))

    def test_wait_for_profile_after_ready(self):
        obj = self.driver()
        obj.dealt = True
        obj.db, obj.pid, obj.initial = Mock(), 1, 4899
        obj.send = Mock()
        ready = {"game": {"phase": "table", "action": "ready"}}
        games = {"game": {"phase": "unknown"}}
        profile = {"game": {"phase": "profile", "credits": 4799}}
        changing = {"game": {"phase": "profile", "credits": 4899}}
        obj.frame = Mock(
            side_effect=[(ready, None)] * 12
            + [
                (games, None),
                (games, None),
                (changing, None),
                (profile, None),
                (profile, None),
            ]
        )
        with (
            patch("farm_once.vision.tab", return_value="open"),
            patch("farm_once.landmarks", return_value=(False, "wait", None)),
            patch("farm_once.vision.ocr", return_value=[]),
            patch("farm_once.profile_tab_visible", return_value=True),
            patch("farm_once.settle") as settle,
            patch("farm_once.time.sleep"),
        ):
            obj.finish()
        self.assertEqual(
            [c.args for c in obj.send.call_args_list],
            [(ready, "back", "back"), (games, (138, 2095), "profile")],
        )
        settle.assert_called_once()
        self.assertEqual(settle.call_args.args[2:4], (4899, 4799))

    def test_large_indices(self):
        red = np.zeros((999, 486), np.uint8)
        # Index height and card positions measured relative to the 1080 x 2220 toolbar.
        tv.cv.polylines(
            red, [np.array([[377, 696], [393, 696], [378, 771]])], False, 1, 7
        )
        tv.cv.fillPoly(
            red, [np.array([[386, 780], [408, 804], [386, 828], [364, 804]])], 1
        )
        masks = (red, np.zeros_like(red))
        self.assertEqual(tv._scan(masks, 698, 899, True), [])
        result = tv._read_hand(masks, 899)
        self.assertEqual([x[-1] for x in result], ["7D"])

    def test_lead_only_from_table(self):
        im = Image.new("RGB", (1080, 2220), (78, 111, 165))
        self.assertIsNone(tv.first_visible_card(im))
        im.paste("white", (0, 1650, 1080, 1980))
        self.assertIsNone(tv.first_visible_card(im))
        im.paste("black", (35, 1710, 49, 1880))
        self.assertEqual(tv.first_visible_card(im), (50, 1780))
        no_cards = {"phase": "unknown"}
        self.assertIsNone(f.move(no_cards, im))
        with (
            patch("farm_once.landmarks", return_value=(True, "lead", None)),
            patch("table_view._read_hand", return_value=[]),
        ):
            self.assertEqual(f.move(no_cards, im), (50, 1780, 540, 940))
        with patch("farm_once.landmarks", return_value=(True, "ready", None)):
            self.assertIsNone(f.move(no_cards, im))

    @patch("farm_once.time.sleep")
    def test_retry_frame_conflict(self, sleep):
        obj = self.driver()
        obj.frame_time = 0
        obj.ref = "local"
        buf = io.BytesIO()
        Image.new("RGB", (1080, 2220)).save(buf, "JPEG")
        pic = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        obj.call.side_effect = [
            f.HTTPError("http://127.0.0.1", 409, "busy", {}, None),
            {"width": 1080, "height": 2220, "pending": False, "image": pic},
        ]
        obj.frame()
        self.assertEqual(obj.call.call_count, 2)
        self.assertTrue(
            all(call.args[0] == "phone/frame" for call in obj.call.call_args_list)
        )

    def test_settle_once(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(live.SCHEMA)
            db.execute(
                "INSERT INTO phones(id,job,status,guard,stake,baseline) VALUES(1,'farm',?,1,100,4999)",
                (f.RUN,),
            )
            db.commit()
            with self.assertRaises(f.Stop):
                f.settle(db, 1, 4999, 4799, f.now())
            f.settle(db, 1, 4999, 4899, f.now())
            with self.assertRaises(f.Stop):
                f.settle(db, 1, 4999, 4899, f.now())
            self.assertEqual(
                db.execute("SELECT COUNT(*),SUM(delta) FROM games").fetchone(),
                (1, -100),
            )
            self.assertEqual(
                db.execute("SELECT guard,job,enabled FROM phones").fetchone(),
                (0, "", 0),
            )
