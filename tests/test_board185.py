"""Overlapping board corners with merged club lobes or split spade stems."""

from itertools import product
from unittest import TestCase

from test_deck_corners import OFFSETS, RANKS, SHAPES, corner

import table_view as tv

# Width of each row in two distorted glyphs. No card identity or position.
STROKES = {
    "C": (4, 5, 7, 7, 7, 6, 6, 10, 16, 18, 18, 19, 18, 17, 17, 9, 2, 2, 3, 4, 5, 7),
    "S": (1, 2, 2, 4, 6, 8, 10, 12, 14, 16, 17, 19, 18, 20, 19, 19, 14, 12, 5),
}


def distorted(card):
    rank, suit = card
    glyph = corner(card)
    top = 6 + len(SHAPES[rank].split())
    glyph[top:] = 0
    for y, width in enumerate(STROKES[suit], top):
        x = (glyph.shape[1] - width) // 2 + OFFSETS[rank]
        glyph[y, x : x + width] = 255
    return glyph


class TableSuits(TestCase):
    def test_both_shapes_at_every_rank(self):
        np = tv.np
        for rank, suit in product(RANKS, STROKES):
            with self.subTest(rank=rank, suit=suit):
                field = np.zeros((180, 180), np.uint8)
                field[20:102, 45:99] = distorted(rank + suit) > 0
                marks = tv._scan((np.zeros_like(field), field), 0, len(field), False)
                self.assertEqual([m[2] for m in marks], [rank + suit])

    def test_covered_attacks_keep_their_suit(self):
        cv, np = tv.cv, tv.np
        for piles in (
            [["6C", "8C"], ["8D", "JD"]],
            [["TH", "AS"], ["TC", "KC"], ["AH", None]],
            [["7C", "8C"]],
        ):
            with self.subTest(piles=piles):
                field = np.full((694, 486, 3), (148, 114, 80), np.uint8)
                for x, pile in zip((56, 202, 350), piles):
                    for j, card in enumerate(pile):
                        if card is None:
                            continue
                        y, u = 300 + 16 * j, x + 42 * j
                        field[y : y + 151, u : u + 94] = 248
                        black = card[1] in STROKES
                        ink = distorted(card) if black and not j else corner(card)
                        field[y + 10 : y + 92, u : u + 54][ink != 0] = (
                            (22, 22, 22) if black else (52, 52, 240)
                        )
                white = cv.inRange(field, (201, 201, 201), (255, 255, 255))
                _, read, complete = tv._read_board(field, tv._masks(field), white)
                self.assertTrue(complete)
                self.assertEqual(read, piles)

    def test_unknown_ink_and_inconclusive_shape_are_not_relabeled(self):
        blob = tv.np.zeros((22, 19), tv.np.uint8)
        blob[:, 4:14] = 1
        for label in ("?", "S", "C"):
            self.assertEqual(tv._board_black_suit(blob, label), label)
