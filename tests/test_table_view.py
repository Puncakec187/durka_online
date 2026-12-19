"""Card analysis, independent rule examples and an optional video regression."""

import io
import os
import unittest
from unittest.mock import patch

import cards
import game_view
import services
import table_view as tv


class MoveTests(unittest.TestCase):
    def test_defence_targets_and_transfer(self):
        hand = ["7S", "9S", "7H", "KD", "TC", "QC"]
        moves = cards.visible_moves(hand, [["QS", None]], "C", "take", transfer=True)
        self.assertEqual(
            moves,
            [
                {"kind": "cover", "target": "QS", "cards": ["TC", "QC"]},
                {"kind": "transfer", "cards": ["QC"]},
            ],
        )
        self.assertEqual(
            cards.visible_moves(["6S", "7C"], [["8C", None]], "C", "take"), []
        )
        self.assertEqual(cards.visible_moves(["AC"], [["AS", None]], "S", "take"), [])
        self.assertEqual(
            cards.visible_moves(["AC"], [["KC", None]], "C", "take")[0]["cards"], ["AC"]
        )

    def test_no_transfer_after_cover(self):
        moves = cards.visible_moves(
            ["9S", "AD", "TC"], [["9H", "TH"], ["9D", None]], "C", "take", transfer=True
        )
        self.assertEqual(
            moves, [{"kind": "cover", "target": "9D", "cards": ["AD", "TC"]}]
        )

    def test_wait_and_unreliable(self):
        for action in ("unknown", "wait", "ready"):
            self.assertEqual(
                cards.visible_moves(["TC"], [["9C", None]], "C", action), []
            )
        self.assertEqual(cards.visible_moves(["TC"], [["9C", None]], None, "take"), [])

    def test_throw_in_and_limits(self):
        for action in ("done", "pass"):
            hand = ["9S", "6H", "KD", "TC", "KC"]
            moves = cards.visible_moves(hand, [["9H", "6C"]], "C", action)
            self.assertEqual(moves, [{"kind": "add", "cards": ["9S", "6H"]}])
            self.assertEqual(
                cards.visible_moves(hand, [["9H", None]] * 6, "C", action), []
            )
        self.assertEqual(
            cards.visible_moves(["9S", "6H"], [], "C", "lead")[0]["cards"], ["9S", "6H"]
        )

    @patch("vsphone.Controller.handle")
    def test_only_text_returned(self, handle):
        handle.side_effect = [
            [{"status": "100", "ref": "private-reference"}],
            {"image": "secret", "game": {"phase": "table", "report": "Стол   Д♠"}},
        ]
        self.assertEqual(services.check_service("game"), "Стол   Д♠")
        self.assertEqual(
            [x.args[0] for x in handle.call_args_list], ["phones", "frame"]
        )


@unittest.skipIf(tv.cv is None or game_view.Image is None, "requires OpenCV and Pillow")
class FrameTests(unittest.TestCase):
    def test_tilted_ace_and_seven_have_different_top_bars(self):
        cv, np = tv.cv, tv.np
        ace = np.zeros((70, 22), np.uint8)
        ace[:6, :17] = 1
        cv.line(ace, (8, 4), (15, 69), 1, 4)
        seven = np.zeros_like(ace)
        seven[:6, 2:19] = 1
        cv.line(seven, (16, 4), (6, 69), 1, 4)
        for tilt in (0.15, 0.17, 0.19):
            self.assertEqual(tv._rank(tv._features(ace, tilt), False), "A")
        for tilt in (-0.05, 0, 0.05):
            self.assertEqual(tv._rank(tv._features(seven, tilt), False), "7")
        # A detached bar must not turn a single stroke into an ace.
        self.assertEqual(tv._rank(tv._features(seven[7:], -0.15), False), "?")

    def test_queen_with_fragmented_club_stem(self):
        cv, np = tv.cv, tv.np
        for height in (24, 25, 26):
            mask = np.zeros((140, 180), np.uint8)
            mask[20:58, 80:83] = mask[20:58, 87:90] = 1
            mask[20:23, 80:90] = 1
            mask[57:60, 78:92] = mask[60:62, 78:81] = mask[60:62, 89:92] = 1
            for x, y in ((85, 67), (79, 75), (91, 75)):
                cv.circle(mask, (x, y), 4, 1, -1)
            mask[74:77, 82:89] = 1
            cv.fillPoly(
                mask, [np.array([[85, 79], [82, 61 + height], [88, 61 + height]])], 1
            )
            marks = tv._scan((np.zeros_like(mask), mask), 0, len(mask), False)
            self.assertEqual(marks, [(78, 20, "QC")] if height <= 25 else [])

    def test_broken_second_letter_of_done_does_not_infer_take(self):
        np = tv.np
        for drop, expected in ((0, "done"), (10, "unknown")):
            mask = np.zeros((999, 486), np.uint8)
            for x, y, w, h in (
                (49, 22, 25, 38),
                (79, 33, 9, 27),
                (89, 33, 10, 23),
                (103, 33, 18, 24 + drop),
                (123, 32, 23, 29 + drop),
            ):
                mask[904 + y : 904 + y + h, x : x + w] = 1
            self.assertEqual(tv._button(mask, 899), expected)

    def test_board_retries_preserve_geometry_and_require_agreement(self):
        np = tv.np
        frame = np.zeros((999, 486, 3), np.uint8)
        white = np.zeros(frame.shape[:2], np.uint8)
        white[300:451, 205:296] = 255
        white[316:467, 237:328] = 255
        # Initial read is in screen coordinates, retries are relative to y=170.
        initial = [(215, 308, "6C")]
        good = [(215, 138, "6C"), (247, 154, "QC")]

        def replay(first, second, third=None):
            with patch.object(
                tv,
                "_scan",
                side_effect=[initial, first, second, third or [], [], [], []],
            ):
                return tv._read_board(frame, tv._masks(frame), white)

        self.assertEqual(replay(good, good)[1:], ([["6C", "QC"]], True))
        self.assertEqual(replay([], good, good)[1:], ([["6C", "QC"]], True))
        shorter = [good[0], (247, 161, "QC")]
        self.assertEqual(replay(shorter, good)[1:], ([["6C", "QC"]], True))
        self.assertEqual(replay(good, shorter)[0][-1], (247, 324, "QC"))
        for conflict in (
            good[:1],
            [good[0], (247, 154, "KC")],
            [good[0], (247, 164, "QC")],
            [good[0], (264, 154, "QC")],
            [good[0], (247, 154, "?C")],
        ):
            self.assertFalse(replay(good, conflict)[2])
        changed = [(215, 138, "7C"), good[1]]
        self.assertFalse(replay(changed, changed)[2])
        # One visible corner cannot erase a second physical card.
        self.assertFalse(replay(good[:1], good[:1])[2])

    def test_fill_one_gap_only_when_both_rereads_keep_existing_cards(self):
        frame = tv.np.zeros((999, 486, 3), tv.np.uint8)
        fan = [
            (16, 74, "QS"),
            (88, 66, "AS"),
            (160, 59, "TD"),
            (232, 53, "TC"),
            (304, 48, "KC"),
            (376, 45, "AC"),
        ]
        full = [(x, y + 659, c) for x, y, c in fan]
        missing = full[:3] + full[4:]
        conflict = list(fan)
        conflict[3] = (232, 53, "JC")
        for a, b, expected in [
            (fan, fan, full),
            (fan, conflict, missing),
            (fan, [], missing),
        ]:
            with patch.object(tv, "_read_hand", side_effect=[a, b]):
                self.assertEqual(tv._recover_gap(frame, missing, 899), expected)
        altered = [(16, 74, "7S"), *fan[1:]]
        with patch.object(tv, "_read_hand", side_effect=[altered, altered]):
            self.assertEqual(tv._recover_gap(frame, missing, 899), missing)

    def test_trump_retry_needs_matching_horizontal_indicators(self):
        np = tv.np
        frame = np.zeros((999, 486, 3), np.uint8)
        masks = tv._masks(frame)
        for alternative, expected in (
            (("C", False), ("C", False)),
            (("S", False), ("?", None)),
            (("C", True), ("?", None)),
            (("?", None), ("?", None)),
        ):
            with patch.object(
                tv,
                "_read_trump",
                side_effect=[("?", None), ("C", False), alternative, ("?", None)],
            ):
                self.assertEqual(tv._trump_and_stock(frame, masks), expected)

    def test_setup_blue_and_green(self):
        for color in [(75, 115, 152), (3, 135, 94)]:
            im = game_view.Image.new("RGB", (216, 444), color)
            for rect in [(0, 0, 216, 26), (98, 110, 110, 122), (80, 222, 90, 234)]:
                im.paste("white", rect)
            im.paste((186, 218, 112), (185, 34, 200, 51))
            self.assertEqual(game_view._phase(im), "unknown")
            im.paste((241, 53, 58), (176, 405, 202, 432))
            self.assertEqual(game_view._phase(im), "setup")

    def make_frame(self):
        # Colored patches, a hand-drawn seven and diamond, no game assets.
        cv, np = tv.cv, tv.np
        a = np.full((1021, 486, 3), (80, 114, 148), dtype=np.uint8)
        a[921:] = (232, 232, 232)
        for x in (318, 393, 455):
            a[949:980, x : x + 12] = (230, 60, 55)
        a[943:999, 216:265] = (100, 10, 90)
        cv.rectangle(a, (147, 759), (338, 920), (252, 252, 252), -1)
        cv.polylines(
            a, [np.array([[165, 781], [179, 781], [165, 846]])], False, (240, 52, 52), 5
        )
        cv.fillPoly(
            a,
            [np.array([[172, 854], [191, 872], [172, 890], [153, 872]])],
            (245, 65, 58),
        )
        cv.fillPoly(
            a, [np.array([[38, 370], [67, 401], [38, 431], [9, 401]])], (245, 65, 58)
        )
        for x in (14, 41, 69, 117, 140, 165):
            a[956:987, x : x + 15] = (240, 65, 55)
        return a

    def test_synthetic_seven(self):
        f = self.make_frame()
        image = game_view.Image.fromarray(f)
        result = tv.read_table(image)
        self.assertEqual(result["hand"], ["7D"])
        self.assertEqual(result["trump"], "D")
        self.assertEqual(result["action"], "lead")
        self.assertEqual(result["moves"], [{"kind": "lead", "cards": ["7D"]}])
        self.assertIn("7♦", result["report"])
        buf = io.BytesIO()
        image.resize((1080, 2220)).save(buf, format="JPEG", quality=80)
        self.assertEqual(game_view.analyze(buf.getvalue())["phase"], "table")

    def test_occluded_card_and_missing_trump(self):
        f = self.make_frame()
        f[373:439, :76] = (80, 114, 148)
        res = tv.read_table(game_view.Image.fromarray(f))
        self.assertTrue(res["uncertain"])
        self.assertEqual(res["moves"], [])
        f = self.make_frame()
        f[300:430, 170:260] = 255
        res = tv.read_table(game_view.Image.fromarray(f))
        self.assertTrue(res["uncertain"])
        self.assertEqual(res["moves"], [])

    def test_other_screen(self):
        image = game_view.Image.fromarray(self.make_frame())
        self.assertIsNone(tv.read_table(image.rotate(90, expand=True)))
        self.assertIsNone(
            tv.read_table(game_view.Image.new("RGB", (1080, 2220), "white"))
        )
        with patch.object(tv, "cv", None):
            self.assertIsNone(tv.read_table(image))

    @unittest.skipUnless(
        os.environ.get("TREFA_SAMPLE_VIDEO"), "optional R-Soft gameplay clip"
    )
    def test_video(self):
        # https://rutube.ru/video/0010fd93fddce906d3a3d9c32c50a5d5/
        cap = tv.cv.VideoCapture(os.environ["TREFA_SAMPLE_VIDEO"])
        self.addCleanup(cap.release)
        for sec, hand, piles, trump, action in [
            (100, "7S 9S 7H KD TC QC", [["QS", None]], "C", "take"),
            (110, "7S 9S 7H 9D KD TC", [], "C", "lead"),
            (115, "9S 7H 9D KD TC", [["7S", "JS"]], "C", "done"),
            (143, "9S 6H 9H KD TC KC", [], "C", "lead"),
            (150, "9S 6H KD TC KC", [["9H", "6C"]], "C", "done"),
            (245, "8C JH KD 6S AS", [["6H", "AH"], ["6D", None]], "S", "wait"),
            (
                265,
                "8C JH 6S AS",
                [["6H", "AH"], ["6D", "TD"], ["TS", "KS"], ["KD", None]],
                "S",
                "pass",
            ),
            (360, "KC JH JS QS AS", [["9D", "6S"]], "S", "wait"),
        ]:
            with self.subTest(sec=sec):
                cap.set(tv.cv.CAP_PROP_POS_MSEC, sec * 1000)
                ok, f = cap.read()
                self.assertTrue(ok)
                result = tv.read_table(game_view.Image.fromarray(f[:, :, ::-1]))
                self.assertFalse(result["uncertain"])
                self.assertEqual(result["hand"], hand.split())
                self.assertEqual(result["piles"], piles)
                self.assertEqual(result["action"], action)
                self.assertEqual(result["trump"], trump)
