"""Dense VSPhone hands. Synthetic corners, no screenshots or device access."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_deck_corners import corner
from test_frame_recovery import photo

import live_turns as lt
import table_snapshot as snap
import table_view as tv

cv, np = tv.cv, tv.np
PACK = ["6S", "7S", "8S", "TS", "AS", "6H", "QH", "6D", "9D", "QD", "7C", "8C", "AC"]


def make(hand, scale):
    border = 250
    a = np.asarray(photo(tone=240).resize((486, 999))).copy()
    a[675:890] = border
    a[300:451, 205:296] = 250
    a[310:392, 202:256][corner("JH") > 0] = (240, 52, 52)
    # Real fan pitch, tilt and overlapping suit windows at 486px width.
    for i, card in enumerate(hand):
        t = i / (len(hand) - 1)
        x = round(30 + 372 * t)
        y = round(737 - 70 * t + 28 * t * t)
        mat = cv.getRotationMatrix2D((27, 3), -5 + 10 * t, scale)
        mat[:, 2] += (x - 27, y - 3)
        mask = cv.warpAffine(corner(card), mat, (486, 899))
        a[y - 5 : 890, x - 20 : x + 65] = border
        a[:899][mask > 128] = (240, 52, 52) if card[1] in "DH" else (20, 20, 20)
    return Image.fromarray(a).resize((1080, 2220))


class DenseRanks(TestCase):
    def test_defence_on_eight_to_thirteen_cards(self):
        for size in range(8, 14):
            for scale in (1.73, 1.82, 1.90, 1.99):
                with self.subTest(size=size, scale=scale):
                    im = make(PACK[:size], scale)
                    g = tv.read_table(im)
                    fresh = tv.read_table(im)
                    self.assertEqual(len(g["hand"]), size)
                    for read, expected in zip(g["hand"], PACK):
                        self.assertTrue(tv._compatible_card(read, expected))
                    if g["uncertain"]:
                        self.assertTrue(g["cover_only"])
                        self.assertNotIn("button", g)
                    drag = (*g["centers"]["QH"], *g["targets"]["JH"])
                    self.assertEqual(lt.turn(g), drag)
                    self.assertEqual(lt.confirm_defence(g, drag, fresh), drag)

    def test_measured_geometry_needs_both_edges_and_all_slots(self):
        for xs, ys, widths in [
            (
                [18, 61, 102, 136, 187, 228, 263, 312, 351, 387],
                [738, 730, 723, 719, 712, 708, 705, 700, 697, 695],
                [23, 17, 22, 35, 18, 20, 27, 20, 23, 29],
            ),
            (
                [18, 66, 113, 149, 206, 253, 292, 344, 389],
                [738, 729, 721, 716, 711, 706, 703, 698, 695],
                [23, 17, 21, 38, 20, 18, 26, 22, 24],
            ),
        ]:
            hand = list(zip(xs, ys, PACK))
            sizes = dict(zip(hand, widths))
            self.assertFalse(tv._spacing_ok(hand))
            self.assertTrue(tv._regular_centers(hand, sizes))
            for i in range(len(hand)):
                self.assertFalse(tv._regular_centers(hand[:i] + hand[i + 1 :], sizes))
            for point in [
                (xs[3] + 16, ys[3], "TS"),
                (xs[3], ys[3] + 28, "TS"),
                (xs[3], ys[3], "??"),
                (xs[3], ys[3], "AS"),
            ]:
                wrong = [*hand[:3], point, *hand[4:]]
                self.assertFalse(tv._regular_centers(wrong, dict(zip(wrong, widths))))

    def test_low_white_fraction_cannot_mask_a_verified_full_fan(self):
        im = make(PACK[:10], 1.90)
        with patch.object(
            tv, "_visible_sources", return_value=["7S", "TS", "AS", "QD"]
        ):
            g = tv.read_table(im)
        self.assertEqual(g["hand"], PACK[:10])
        self.assertFalse(g["uncertain"])
        self.assertEqual(lt.turn(g), (*g["centers"]["QH"], *g["targets"]["JH"]))

    def test_conflicting_suit_or_slot_cannot_authorize_a_full_read(self):
        masks = (tv.np.zeros((999, 486), tv.np.uint8),) * 2
        slots = [(16 + 42 * i, 72 - 4 * i, 20, 75, 0) for i in range(10)]
        good = dict(enumerate(PACK[:10]))
        with patch.object(tv, "_rank_slots", return_value=slots):
            for bad in ("QS", "6D", "JC"):
                conflict = {**good, 6: bad}
                with patch.object(
                    tv, "_isolated_indices", side_effect=[good, good, conflict]
                ):
                    found = tv._separate_fan(masks, 899, [], {})
                    self.assertNotIn("QH", [c for x, y, c in found])
            with patch.object(tv, "_isolated_indices", return_value=good):
                prior = [(16, 731, "9S")]
                self.assertIs(tv._separate_fan(masks, 899, prior, {}), prior)
                prior = [(45, 731, "6S")]
                self.assertIs(tv._separate_fan(masks, 899, prior, {}), prior)
            # Merged suit lobes would put a diamond between two hearts.
            split = {**good, 2: "8H", 3: "TD", 4: "AH"}
            with patch.object(tv, "_isolated_indices", return_value=split):
                self.assertEqual(tv._separate_fan(masks, 899, [], {}), [])

    def test_replay_keeps_rank_strokes_even_when_suits_merge(self):
        im = make(PACK[:12], 1.9)
        state = tv.read_table(im)
        data = snap.encode(im, state)
        read = tv.read_table(snap.decode(data))
        self.assertEqual(len(read["hand"]), 12)
        self.assertEqual(
            lt.turn(read), (*read["centers"]["QH"], *read["targets"]["JH"])
        )
