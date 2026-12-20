"""Incomplete JPEGs, stale frames and long waits, entirely offline."""

import io
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from PIL import Image

import live
import live_phone as lp
import live_turns as turns
import table_view as tv


def photo(thick=4, tone=168):
    # Draw three sevens defending against an ace. Only the faint 7D can cover AH.
    a = np.full((999, 486, 3), (80, 114, 148), dtype=np.uint8)
    a[899:] = 232
    a[980:, 200:400] = (80, 114, 148)
    a[675:890, :] = 250
    red, black = (240, 52, 52), (10, 10, 10)
    for x in (318, 393, 455):
        a[913:959, x : x + 12] = red
    for i, x in enumerate((38, 64, 90, 116)):
        a[920 : 950 + int(i >= 2) * 10, x : x + 12] = red
    cv.fillPoly(a, [np.array([[38, 370], [67, 401], [38, 431], [9, 401]])], red)
    for x, color, t in [(35, black, 0), (170, (tone, 52, 52), 1), (307, red, 2)]:
        cv.polylines(
            a,
            [np.array([[x - 10, 715], [x + 8, 715], [x - 8, 782]])],
            False,
            color,
            thick if t == 1 else 4,
        )
        if t == 2:
            cv.circle(a, (x - 7, 805), 9, color, -1)
            cv.circle(a, (x + 7, 805), 9, color, -1)
            cv.fillPoly(a, [np.array([[x - 15, 809], [x + 15, 809], [x, 829]])], color)
        else:
            cv.fillPoly(
                a, [np.array([[x, 795], [x + 16, 813], [x, 831], [x - 16, 813]])], color
            )
    a[300:451, 205:296] = 255
    x = 217
    cv.line(a, (x - 5, 308), (x + 6, 308), red, 3)
    cv.line(a, (x, 310), (x, 348), red, 3)
    for u in (-4, 4):
        cv.circle(a, (x + u, 357), 5, red, -1)
    cv.fillPoly(a, [np.array([[x - 9, 358], [x + 9, 358], [x, 371]])], red)
    buf = io.BytesIO()
    Image.fromarray(a).resize((1080, 2220)).save(buf, format="JPEG", quality=80)
    return Image.open(buf).convert("RGB")


class FrameRecovery(TestCase):
    def setUp(self):
        self.im = photo()
        self.raw = tv.read_table(self.im)
        self.clean = tv.read_table(photo(tone=240))

    def test_jpeg_repairs_missing_rank_without_guessing_a_suit(self):
        for thickness in (4, 6):
            with self.subTest(thickness=thickness):
                im = photo(thick=thickness)
                raw = tv.read_table(im)
                self.assertEqual(raw["issue"], "hand")
                self.assertEqual(raw["hand"], ["7S", "?D", "7H"])
                self.assertIsNone(turns.turn(raw))
                fresh = tv.recover_frame(im, raw)
                self.assertTrue(fresh["rescanned"])
                self.assertEqual(fresh["hand"], ["7S", "7D", "7H"])
                self.assertEqual(
                    turns.turn(fresh),
                    (*fresh["centers"]["7D"], *fresh["targets"]["AH"]),
                )
                self.assertEqual(raw["hand"][1], "?D")

    def test_faint_corner_requires_stall_memory_and_two_local_reads(self):
        opts = {"stalled": True, "trump": "D", "expected": {"7S", "7D", "7H"}}
        im = photo(tone=158)
        raw = tv.read_table(im)
        self.assertEqual(raw["hand"], ["7S", "7H"])
        fixed = tv.recover_frame(im, raw, **opts)
        self.assertTrue(fixed.get("faint_recheck"))
        self.assertEqual(fixed["hand"], self.clean["hand"])
        self.assertEqual(
            turns.turn(fixed), (*fixed["centers"]["7D"], *fixed["targets"]["AH"])
        )
        for conflict in (
            {"stalled": False},
            {"expected": None},
            {"trump": "S"},
            {"expected": {"7S", "8D", "7H"}},
            {"discarded": {"7D"}},
            {"discarded": {"AH"}},
        ):
            self.assertIs(tv.recover_frame(im, raw, **{**opts, **conflict}), raw)
        faint = photo(tone=152)
        unknown = tv.read_table(faint)
        self.assertIs(tv.recover_frame(faint, unknown, **opts), unknown)

    def test_retry_respects_confirmed_hand_and_discards(self):
        for restriction in (
            {"discarded": {"7D"}},
            {"discarded": {"AH"}},
            {"expected": {"7S", "9D", "7H"}},
        ):
            self.assertIs(tv.recover_frame(self.im, self.raw, **restriction), self.raw)

    def test_missing_symbol_or_disagreement_keeps_raw_frame(self):
        for conflict in (
            None,
            self.raw,
            {**self.clean, "trump": "H"},
            {**self.clean, "hand": ["7S", "9D", "7H"]},
            {**self.clean, "piles": [["KH", None]]},
            {**self.clean, "stock_empty": False},
            {**self.clean, "action": "pass"},
            {**self.clean, "targets": {"AH": [10, 20]}},
        ):
            with patch.object(tv, "read_table", side_effect=[self.clean, conflict]):
                self.assertIs(tv.recover_frame(self.im, self.raw), self.raw)

    def test_no_overwriting_known_faces_or_adding_unseen_cards(self):
        with patch.object(tv, "read_table", return_value=self.clean):
            for change in (
                {"trump": "C"},
                {"hand": ["7S", "?H", "7H"]},
                {"hand": ["7S", "7H"]},
                {"hand": ["7S", "8D", "7H"]},
                {"piles": [["AD", None]]},
                {"piles": [["AH", "??"]]},
            ):
                g = {**self.raw, **change}
                self.assertIs(tv.recover_frame(self.im, g), g)
            self.assertIs(tv.recover_frame(self.im, self.raw, trump="S"), self.raw)
            short = {**self.raw, "hand": ["7S", "7H"]}
            self.assertTrue(
                tv.recover_frame(self.im, short, expected=set(self.clean["hand"]))[
                    "rescanned"
                ]
            )

    def test_no_extra_work_on_clean_or_transient_frames(self):
        with patch.object(tv, "read_table") as scan:
            for g in (
                self.clean,
                {**self.raw, "action": "wait"},
                {**self.raw, "issue": "transition"},
                {**self.raw, "action": "ready"},
                {**self.raw, "cover_only": True},
                {**self.raw, "attack_check": {"button": [204, 2104]}},
                {**self.raw, "throw_suits": "C"},
                {"phase": "profile"},
            ):
                self.assertIs(tv.recover_frame(self.im, g), g)
            scan.assert_not_called()


class LiveReading(TestCase):
    def setUp(self):
        self.db = live.Live(":memory:")
        self.addCleanup(self.db.db.close)
        self.ports = []
        for i in (1, 2):
            code = f"DEVICE000{i}"
            self.db.sql(
                """INSERT INTO phones(id,key,suffix,online,enabled,job,started,stake,phase)
                VALUES(?,?,?,1,1,'farm',123,100,'table')""",
                (i, live.identifier(code), f"…000{i}"),
            )
            self.db.refs[i] = code
            port = lp.Port(self.db, i, code)
            port.phase = "playing"
            port.act = Mock()
            self.ports.append(port)
        self.port = self.ports[0]
        self.p = self.db.phone(1)
        self.im = photo()
        self.raw = tv.read_table(self.im)

    def frame(self, i, state=None):
        g = deepcopy(self.raw if state is None else state)
        return ({"frame": i, "game": g}, self.im, g)

    def test_retries_observe_once_and_require_a_new_receipt(self):
        a, b = self.frame(1), self.frame(2)
        self.port.capture = Mock(side_effect=[a, b])
        with patch.object(
            self.port.memory, "observe", wraps=self.port.memory.observe
        ) as observe:
            f, im, g = self.port.read()
            self.assertEqual(observe.call_count, 1)
            self.port.act.assert_not_called()
            self.assertIs(g, f["game"])
            self.assertTrue(g["rescanned"])
            self.port.play(f, im, g, self.p)
            self.assertEqual(observe.call_count, 2)
            self.assertEqual(self.port.capture.call_count, 2)
        actual = b[0]["game"]
        point = (*actual["centers"]["7D"], *actual["targets"]["AH"])
        self.port.act.assert_called_once_with(b[0], point, "farm")

    def test_changed_fresh_frame_blocks_recovered_drag(self):
        other = {**self.raw, "action": "wait", "issue": "wait"}
        self.port.capture = Mock(side_effect=[self.frame(1), self.frame(2, other)])
        self.port.play(*self.port.read(), self.p)
        self.port.act.assert_not_called()
        self.assertEqual(self.db.phone(1)["status"], "Ждём хода")

    def test_not_used_for_delivery(self):
        self.db.sql("update phones set job='delivery' where id=1")
        self.port.capture = Mock(return_value=self.frame(1))
        with patch.object(tv, "recover_frame") as retry:
            self.port.read()
            retry.assert_not_called()

    def test_duplicate_warnings_are_local_and_wait_is_not_an_error(self):
        wait = {**self.raw, "action": "wait", "issue": "wait"}
        with patch.object(lp.time, "monotonic", return_value=100) as clock:
            for t in (100, 110):
                clock.return_value = t
                self.port.play(*self.frame(t, wait), self.p)
            self.assertEqual(self.db.phone(1)["status"], "Ждём хода")
            for t in (111, 112, 114):
                clock.return_value = t
                self.port.play(*self.frame(t), self.p)
            self.assertEqual(self.db.sql("SELECT * FROM logs"), [])
            for t in (115, 118, 123):
                clock.return_value = t
                self.port.play(*self.frame(t), self.p)
            self.assertIn("12 с", self.db.phone(1)["status"])
            self.ports[1].play(*self.frame(124), self.db.phone(2))
            self.assertEqual(self.db.phone(2)["status"], "Уточняю карты в руке")
            self.port.play(*self.frame(125, wait), self.p)
        logs = self.db.sql("SELECT note FROM logs")
        self.assertEqual(len(logs), 1)
        self.assertIn("Телефон 1", logs[0]["note"])
        self.assertIn("?♦", logs[0]["note"])
        self.assertNotIn("DEVICE", logs[0]["note"])
        self.assertEqual(self.db.notifications, [])
        self.assertIsNone(self.port._read_stall)
        self.port.act.assert_not_called()
