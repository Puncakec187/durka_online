"""Game 461. The left attack and the trump face are separated before closing."""

from itertools import product
from unittest import TestCase

import table_view as tv
from cards import RANKS, SUITS

cv, np = tv.cv, tv.np


def face(cover=False, joined=False):
    w = np.zeros((690, 486), np.uint8)
    box = cv.boxPoints(((109, 484), (91, 151), -8)).round().astype(np.int32)
    cv.fillConvexPoly(w, box, 255)
    w[401:487, :51] = 255
    if cover:
        b = cv.boxPoints(((132, 501), (91, 151), 6)).round().astype(np.int32)
        cv.fillConvexPoly(w, b, 255)
    if joined:
        w[432:459, :80] = 255
    return w


class LeftEdge(TestCase):
    def test_clipped_attack_works_for_every_card(self):
        white = face()
        before = white.copy()
        for rank, suit in product(RANKS, SUITS):
            card = rank + suit
            for x in (63, 68):
                with self.subTest(card=card, x=x):
                    boxes = []
                    self.assertEqual(
                        tv._piles(white, [(x, 418, card)], trace=boxes),
                        ([[card, None]], True),
                    )
                    self.assertTrue(boxes[0]["left_single"])
        np.testing.assert_array_equal(white, before)

    def test_hidden_second_corner_never_authorizes_cover(self):
        white = face(cover=True)
        a, b = (68, 418, "7S"), (95, 438, "AC")
        self.assertEqual(tv._piles(white, [a, b]), ([["7S", "AC"]], True))
        for marks in ([a], [b], []):
            with self.subTest(marks=marks):
                self.assertFalse(tv._piles(white, marks)[1])

    def test_need_an_independent_face_and_one_top_left_index(self):
        self.assertFalse(tv._piles(face(joined=True), [(68, 418, "KD")])[1])
        for marks in ([], [(95, 438, "7H")], [(63, 418, "KC"), (68, 418, "KD")]):
            with self.subTest(marks=marks):
                self.assertFalse(tv._piles(face(), marks)[1])

    def test_six_piles_with_one_target(self):
        white = face()
        marks = [(68, 418, "7S")]
        for x, y, a, b in [
            (56, 202, "KS", "QC"),
            (205, 202, "KD", "7C"),
            (353, 202, "7D", "JC"),
            (205, 405, "7H", "JH"),
            (353, 405, "JS", "QS"),
        ]:
            white[y : y + 151, x : x + 91] = 255
            white[y + 16 : y + 167, x + 30 : x + 121] = 255
            marks.extend([(x + 10, y + 12, a), (x + 40, y + 28, b)])
        piles, ok = tv._piles(white, sorted(marks))
        self.assertTrue(ok)
        self.assertEqual(len(piles), 6)
        self.assertEqual([a for a, b in piles if b is None], ["7S"])
