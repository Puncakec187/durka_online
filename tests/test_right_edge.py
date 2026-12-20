"""Right-side table crop, including both stalls in game 104. No phone I/O."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import canvas

import live_turns as turns
import strategy
import table_view as tv


def frame(action, *, shift=0, hidden=False, extra=False, height=169):
    a = canvas()
    if action == "pass":
        rects = [(62, 303, 124, 184), (200, 301, 130, 181), (356, 303, 95, height)]
        marks = [
            (70, 314, "9S"),
            (102, 332, "AS"),
            (208, 316, "9D"),
            (245, 331, "9C"),
            (364, 313, "AH"),
        ]
        fan = [
            (16, 738, "JS"),
            (101, 725, "QS"),
            (184, 713, "QH"),
            (271, 705, "KH"),
            (362 + shift, 698, "AD"),
        ]
    else:
        rects = [(63, 303, 123, 182), (207, 304, 119, 175), (355, 303, 96, height)]
        marks = [
            (72, 314, "9S"),
            (99, 330, "JS"),
            (216, 316, "9H"),
            (241, 327, "KH"),
            (363, 314, "9D"),
        ]
        fan = [
            (17, 737, "8H"),
            (126, 721, "8D"),
            (226 + shift, 710, "QD"),
            (340, 700, "7C"),
        ]
    for x, y, w, h in rects:
        a[y : y + h, x : x + w] = 255
    if hidden:
        # A second face extends outside the table crop. Its corner was missed.
        a[319 : 303 + height, 385:479] = 255
    if extra:
        marks.append((395, 329, "KC"))
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=("C", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(
            tv,
            "_scan",
            side_effect=lambda layers, start, *args, **kw: marks if start else [],
        ),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class RightEdge(TestCase):
    def test_patterned_discard_pile_cannot_hide_new_attack(self):
        # Game 110. White diamonds in the right-hand patterned back touch
        # one another only AFTER closing. A continuous second face must stay.
        a = canvas()
        a[300:481, 54:184] = 255
        a[302:485, 207:333] = 255
        for x in range(458, 486, 10):
            for y in range(356, 458, 12):
                a[y : y + 6, x : x + 6] = 255
        marks = [
            (63, 316, "8S"),
            (97, 329, "TS"),
            (216, 313, "8H"),
            (246, 330, "9H"),
            (360, 316, "9S"),
        ]
        fan = [(18, 738, "QS"), (125, 721, "KS"), (232, 708, "8D"), (336, 699, "JD")]

        def read():
            with (
                patch.object(tv, "_button", return_value="take"),
                patch.object(tv, "_trump_and_stock", return_value=("C", False)),
                patch.object(tv, "_read_hand", return_value=fan),
                patch.object(
                    tv,
                    "_scan",
                    side_effect=lambda layers, start, *args, **kw: (
                        marks if start else []
                    ),
                ),
            ):
                return tv.read_table(Image.fromarray(a).resize((1080, 2220)))

        # Slight tilt makes the face wider than 99 px on the horizontal axis.
        polygon = tv.cv.boxPoints(((402, 380), (91, 151), -5)).astype("int32")
        tv.cv.fillPoly(a, [polygon], (255, 255, 255))
        with patch.object(tv, "_remove_rim_flecks"):
            self.assertTrue(read()["uncertain"])
        first, fresh = read(), read()
        self.assertFalse(fresh["uncertain"])
        self.assertEqual(fresh["piles"][-1], ["9S", None])
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"]["QS"], *fresh["targets"]["9S"]), "farm"
        )
        a[328:469, 385:478] = 255
        hidden = read()
        self.assertTrue(hidden["uncertain"])
        play(first, hidden).assert_not_called()

    def test_pass_after_throw_still_adds_matching_ace(self):
        memory = strategy.TableMemory()
        for _ in range(2):
            before = view("JS QS QH KH AH AD", [["9S", "AS"], ["9D", "9C"]], "done")
            memory.observe(before)
        memory.played(before, (*before["centers"]["AH"], *before["throw_target"]))
        first, fresh = frame("pass"), frame("pass", shift=2)
        for g in (first, fresh):
            memory.observe(g)
            self.assertFalse(g["uncertain"])
            self.assertEqual(g["piles"][-1], ["AH", None])
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"]["AD"], *fresh["throw_target"]), "farm"
        )

    def test_defence_without_history_uses_diamond_queen_not_trump(self):
        first, fresh = frame("take"), frame("take", shift=2)
        memory = strategy.TableMemory()
        for g in (first, fresh):
            memory.observe(g)
            self.assertFalse(g["uncertain"])
            self.assertEqual(g["piles"][-1], ["9D", None])
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"]["QD"], *fresh["targets"]["9D"]), "farm"
        )

    def test_second_face_outside_crop_is_not_a_single(self):
        for action in ("take", "pass"):
            for h in (156, 169):
                with self.subTest(action=action, h=h):
                    g = frame(action, hidden=True, height=h)
                    self.assertTrue(g["uncertain"])
                    self.assertNotIn("edge_check", g)
                    self.assertIsNone(turns.turn(g))
                    play(frame(action), g).assert_not_called()
            pair = frame(action, hidden=True, extra=True)
            self.assertEqual(pair["piles"][-1][1], "KC")
            play(frame(action), pair).assert_not_called()

    def test_tilted_index_and_card_measured_from_pixels(self):
        cv = tv.cv
        base = np.full((999, 486, 3), (150, 115, 77), np.uint8)
        cv.rectangle(base, (355, 300), (450, 468), (252, 252, 252), -1)
        red = (46, 52, 231)
        cv.polylines(
            base, [np.array([[363, 310], [373, 310], [365, 350]])], False, red, 2
        )
        cv.fillPoly(
            base, [np.array([[368, 356], [377, 366], [368, 376], [359, 366]])], red
        )
        for angle in (-4, -2, 0, 2, 4):
            with self.subTest(angle=angle):
                im = cv.warpAffine(
                    base,
                    cv.getRotationMatrix2D((402, 384), angle, 1),
                    (486, 999),
                    borderValue=(150, 115, 77),
                )
                marks = tv._scan(tv._masks(im), 170, 636, False)
                white = cv.inRange(im, (201, 201, 201), (255, 255, 255))
                trace = []
                self.assertEqual(
                    tv._piles(white, marks, trace=trace), ([["7D", None]], True)
                )
                self.assertEqual(trace[0]["rect"][0] + trace[0]["rect"][2], 451)
                self.assertIn("edge_size", trace[0])

    def test_ambiguous_corner_or_oversize_stays_blocked(self):
        for x, h, dx, dy, code in (
            (200, 169, 8, 11, "9D"),
            (355, 169, 8, 11, "?D"),
            (355, 169, 8, 24, "9D"),
            (355, 169, 35, 11, "9D"),
            (355, 179, 8, 11, "9D"),
            (355, 174, 8, 11, "9D"),
        ):
            w = np.zeros((694, 486), np.uint8)
            w[303 : 303 + h, x : x + 96] = 255
            self.assertFalse(tv._piles(w, [(x + dx, 303 + dy, code)])[1])

    def test_disconnected_graphic_beyond_crop_does_not_hide_card(self):
        white = np.zeros((694, 486), np.uint8)
        white[303:472, 355:451] = 255
        white[342:407, 465:481] = 255
        self.assertEqual(tv._piles(white, [(363, 314, "9D")]), ([["9D", None]], True))
