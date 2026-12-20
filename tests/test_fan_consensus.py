"""One spurious low mark between otherwise agreed corners. No saved frames."""

from unittest import TestCase
from unittest.mock import patch

import table_view as tv

CLEAN = [
    (16, 737, "AS"),
    (102, 723, "KC"),
    (189, 713, "JD"),
    (267, 706, "QD"),
    (349, 698, "QH"),
]
NOISY = [*CLEAN[:2], (154, 743, "??"), *CLEAN[2:]]


class FanConsensus(TestCase):
    def test_scales_from_archived_fan(self):
        # The 0.87 scan alone reports an extra mark below both neighbours.
        scans = [
            [],
            [
                (14, 68, "AS"),
                (89, 56, "KC"),
                (134, 73, "??"),
                (164, 47, "JD"),
                (232, 41, "QD"),
                (304, 34, "QH"),
            ],
            [
                (13, 63, "AS"),
                (82, 52, "KC"),
                (151, 43, "JD"),
                (213, 37, "QD"),
                (280, 32, "QH"),
            ],
            [(15, 72, "AS"), (94, 59, "KC"), (173, 49, "JD"), (245, 43, "QD")],
            [
                (14, 66, "AS"),
                (86, 54, "KC"),
                (158, 45, "JD"),
                (224, 39, "QD"),
                (294, 33, "QH"),
            ],
        ]
        mask = tv.np.zeros((999, 486), tv.np.uint8)
        with patch.object(tv, "_scan", side_effect=scans):
            result = tv._read_hand((mask, mask), 899)
        self.assertEqual(
            result, [(round(x / 0.8), 659 + round(y / 0.8), c) for x, y, c in scans[2]]
        )

    def test_no_rank_specific_exception(self):
        fan = [(21, 739, "7H"), (124, 721, "TD"), (228, 711, "8S"), (334, 700, "AC")]
        extra = [*fan[:2], (177, 748, "??"), *fan[2:]]
        shifted = [(x + 2, y - 2, c) for x, y, c in fan]
        self.assertIs(tv._fan_consensus(extra, [extra, shifted, fan]), shifted)

    def test_repeated_or_conflicting_read_vetoes_correction(self):
        for other in (
            NOISY.copy(),
            [*CLEAN[:2], (154, 743, "?H"), *CLEAN[2:]],
            [*CLEAN[:2], (154, 743, "9H"), *CLEAN[2:]],
            [(25, 737, "AS")],
            [(16, 737, "AC")],
        ):
            self.assertIs(
                tv._fan_consensus(NOISY, [NOISY, CLEAN, CLEAN.copy(), other]), NOISY
            )
        self.assertIs(tv._fan_consensus(NOISY, [NOISY, CLEAN, CLEAN[:-1]]), NOISY)

    def test_missing_card_in_a_real_slot_is_preserved(self):
        for x, y, c in ((154, 718, "??"), (154, 743, "?C"), (154, 743, "7?")):
            extra = [*CLEAN[:2], (x, y, c), *CLEAN[2:]]
            self.assertIs(tv._fan_consensus(extra, [extra, CLEAN, CLEAN.copy()]), extra)
        hidden = [
            (x, 720, c)
            for x, c in zip(
                (16, 84, 152, 220, 288, 356), ("AS", "KC", "??", "JD", "QD", "QH")
            )
        ]
        hidden[2] = (152, 744, "??")
        short = [*hidden[:2], *hidden[3:]]
        self.assertIs(tv._fan_consensus(hidden, [hidden, short, short.copy()]), hidden)
