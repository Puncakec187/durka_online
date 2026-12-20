"""Overlapping hand indices, with no access to live screens or accounts."""

from unittest import TestCase

from PIL import Image
from test_deck_corners import corner
from test_dense_ranks import make

import live_turns as turns
import table_snapshot as snapshot
import table_view as tv

np = tv.np
FAN = ["6S", "8S", "TS", "8C", "TC", "AC", "6D", "7D", "8D", "9D", "QD", "AD"]


def crowded(scale, gap=None):
    a = np.asarray(make(FAN, scale).resize((486, 999))).copy()
    a[300:451, 200:296] = 250
    a[310:392, 202:256][corner("JC") > 0] = (20, 20, 20)
    if gap is not None:
        # Erase only the middle of the rank, leaving the suit visible.
        t = gap / (len(FAN) - 1)
        x = round(30 + 372 * t)
        y = round(737 - 70 * t + 28 * t * t)
        a[y + 20 : y + 51, x - 17 : x + 16] = 250
    return Image.fromarray(a).resize(snapshot.SIZE)


class CrowdedFan(TestCase):
    def test_adjacent_rank_and_clipped_two_digit_index(self):
        # The zero has lost some ink and is slightly lighter than the 1.
        # A previous rank also lies within the horizontal pairing window.
        for color in range(2):
            masks = [np.zeros((240, 486), np.uint8) for _ in range(2)]
            m = masks[color]
            m[71:151, 19:42] = 1
            m[68:148, 50:57] = 1
            m[68:72, 57:64] = 1
            m[68:148, 67:73] = 1
            m[68:73, 73:83] = 1
            m[143:148, 73:83] = 1
            slots = tv._rank_slots(masks)
            self.assertEqual([s[:3] for s in slots], [(19, 71, 23), (50, 68, 33)])
            labels, parts = tv._parts(m)
            prev, one, zero = sorted(parts, key=lambda p: p[1])
            self.assertFalse(tv._ten_neighbour(labels, prev, one, 2))
            self.assertTrue(tv._ten_neighbour(labels, one, zero, 2))

    def test_dense_multisuit_tens(self):
        for suits in ("CDH", "CHS"):
            cards = ["9C", "TC", "JC", "KC", "TD", "KD", "TH", "JH", "QH", "KH"]
            hand = [r + suits["CDH".index(s)] for r, s in cards]
            for scale in (1.73, 1.99):
                with self.subTest(suits=suits, scale=scale):
                    self.assertEqual(tv.read_table(make(hand, scale))["hand"], hand)

    def test_defence_with_one_unreadable_rank_uses_only_visible_cards(self):
        for scale in (1.73, 1.82, 1.90, 1.99):
            with self.subTest(scale=scale):
                im = crowded(scale, gap=8)
                state = tv.read_table(im)
                reread = tv.read_table(snapshot.decode(snapshot.encode(im, state)))
                for read in (state, reread):
                    self.assertTrue(read["cover_only"])
                    self.assertNotIn("button", read)
                    self.assertNotIn(FAN[8], read["centers"])
                    self.assertLessEqual(set(read["centers"]), set(FAN))
                    drag = (*read["centers"]["AC"], *read["targets"]["JC"])
                    self.assertEqual(turns.turn(read), drag)
                    self.assertEqual(turns.confirm_defence(read, drag, reread), drag)

    def test_hidden_source_is_never_reconstructed_from_pitch(self):
        read = tv.read_table(crowded(1.90, gap=FAN.index("AC")))
        self.assertNotIn("AC", read.get("centers", {}))
        self.assertNotIn("AC", read.get("cover_cards", []))
        self.assertNotIn("button", read)

    def test_requires_both_edges_and_rejects_multiple_holes(self):
        slots = [(18 + 34 * i, 78 - i * 4, 20, 80, 0) for i in range(12)]
        interrupted = slots[:4] + slots[5:]
        self.assertTrue(tv._interrupted_fan(interrupted))
        for partial in (
            slots,
            interrupted[1:],
            interrupted[:-1],
            slots[:4] + slots[6:],
        ):
            self.assertFalse(tv._interrupted_fan(partial))
