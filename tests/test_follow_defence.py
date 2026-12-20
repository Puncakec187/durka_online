"""Two real right-edge stalls reconstructed from the logged corner coordinates."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import canvas

import live_turns as turns
import strategy
import table_view as tv


def prepare(second, *, reject=False, wrong_history=False):
    m = strategy.TableMemory()
    if second:
        for _ in range(2):
            before = view("AS KC JD QD 9H QH", [["8S", None]], "take", trump="H")
            m.observe(before)
        m.played(before, (*before["centers"]["AS"], *before["targets"]["8S"]))
        if wrong_history:
            m.hand.confirmed.discard("KC")
        for _ in range(2):
            g = view(
                "KC ?? JD QD 9H QH", [["8S", "AS"], ["AC", None]], "take", trump="H"
            )
            g.update(uncertain=True, cover_only=True, issue="hand")
            m.observe(g)
        m.played(g, (*g["centers"]["9H"], *g["targets"]["AC"]), rejected=reject)
        for action, card in (("take", "9H"), ("wait", None)):
            transition = view(
                "KC JD QD QH", [["8S", "AS"], ["AC", card]], action, trump="H"
            )
            transition.update(uncertain=True, issue="transition")
            m.observe(transition)
    else:
        for _ in range(2):
            g = view("9S KS QC JH AH 8D", [["9C", None]], "take", trump="D")
            m.observe(g)
        m.played(g, (*g["centers"]["QC"], *g["targets"]["9C"]))
        for _ in range(2):
            g = view("9S KS JH AH 8D", [["9C", "QC"], ["QH", None]], "take", trump="D")
            m.observe(g)
        m.played(g, (*g["centers"]["AH"], *g["targets"]["QH"]), rejected=reject)
        m.observe(view("9S KS JH 8D", [["9C", "QC"], ["QH", "AH"]], "wait", trump="D"))
    return m


def scan(second, mode):
    a = canvas()
    if second:
        fan = [(16, 737, "KC"), (124, 721, "JD"), (226, 710, "QD"), (331, 702, "QH")]
        marks = [
            (64, 317, "8S"),
            (102, 328, "AS"),
            (217, 314, "AC"),
            (250, 331, "9H"),
            (359, 318, "9S"),
        ]
        a[303:482, 56:185] = 255
        a[304:487, 209:336] = 255
        a[304:462, 350:451] = 255
        a[304:468, 451 : 486 if mode == 2 else 480] = 255
    else:
        fan = [(18, 738, "9S"), (125, 721, "KS"), (231, 708, "JH"), (338, 700, "8D")]
        marks = [
            (67, 312, "9C" if mode else "9S"),
            (94, 328, "QC"),
            (216, 313, "QH"),
            (251, 328, "AH"),
            (358, 317, "QS"),
        ]
        a[299:481, 58:182] = 255
        a[302:482, 208:334] = 255
        a[302:461, 349:451] = 255
        a[302 : 467 if mode else 461, 451:486] = 255
    im = Image.fromarray(a).resize((1080, 2220))
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(
            tv, "_trump_and_stock", return_value=("H" if second else "D", False)
        ),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(
            tv,
            "_scan",
            side_effect=lambda masks, start, *args, **kw: marks if start else [],
        ),
    ):
        return tv.read_table(im)


def recover(memory, reads, **kw):
    opts = {
        "last_cover": memory.own.last_cover(),
        "trump": memory.trump,
        "discarded": memory.out,
        "expected": memory.hand.expected,
    }
    with patch.object(tv, "read_table", side_effect=reads[1:]):
        return tv.recover_frame(object(), reads[0], **{**opts, **kw})


class FollowDefence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = [scan(False, 0), scan(False, 1)]
        cls.second = [scan(True, i) for i in range(3)]

    def test_both_phones_require_unchanged_fresh_capture(self):
        for second, reads, card, target in (
            (False, self.first, "KS", "QS"),
            (True, self.second, "QH", "9S"),
        ):
            with self.subTest(second=second):
                m = prepare(second)
                self.assertIsNone(turns.turn(reads[0]))
                if second:
                    self.assertFalse(m.own.pending.verified)
                    self.assertFalse(m.own.pending.can_replan)
                frames = []
                for _ in range(2):
                    g = recover(m, deepcopy(reads))
                    m.observe(g)
                    self.assertTrue(g.get("following_cover"))
                    self.assertTrue(g["uncertain"])
                    self.assertEqual(g["cover_cards"], [card])
                    self.assertNotIn("button", g)
                    frames.append(g)
                play(*frames).assert_called_once_with(
                    "new", (*g["centers"][card], *g["targets"][target]), "farm"
                )
                play(frames[0], reads[0]).assert_not_called()
                shifted = deepcopy(g)
                shifted["targets"][target][0] += 32
                play(frames[0], shifted).assert_not_called()
                if not second:
                    self.assertIn("9S", m.hand.confirmed)
                    self.assertEqual(g["piles"][0], ["9C", "QC"])

    def test_no_guessing_from_failed_drag_or_old_memory(self):
        for second, reads in ((True, self.second), (False, self.first)):
            self.assertIsNone(prepare(second, reject=True).own.last_cover())
            m = prepare(second)
            for conflict in (
                {"discarded": {reads[0]["piles"][-1][0]}},
                {"expected": {"6C"}},
                {"trump": None},
            ):
                self.assertIs(recover(m, reads, **conflict), reads[0])
            m.observe(deepcopy(reads[0]), epoch=1)
            self.assertIsNone(m.own.last_cover())
        self.assertIsNone(prepare(True, wrong_history=True).own.last_cover())

    def test_cannot_recolour_an_unconfirmed_or_legal_pair(self):
        m = prepare(False)
        m.own.board.confirmed.clear()
        self.assertIs(recover(m, self.first), self.first[0])
        m = prepare(False)
        reads = deepcopy(self.first)
        reads[0]["piles"][0][0] = "9H"
        self.assertIs(recover(m, reads), reads[0])

    def test_no_trump_without_agreement_and_full_geometry(self):
        m = prepare(True)
        for field in ("shape", "hand", "piles", "center", "target", "stock"):
            reads = deepcopy(self.second)
            fresh = reads[-1]
            check = fresh["follow_check"]
            if field == "shape":
                check["both"] = False
            elif field == "hand":
                fresh["hand"][0] = "6C"
            elif field == "piles":
                fresh["piles"][0][1] = "KS"
            elif field == "center":
                check["centers"]["QH"][0] += 32
            elif field == "target":
                check["targets"]["9S"][1] += 25
            else:
                fresh["stock_empty"] = True
            self.assertIs(recover(m, reads), reads[0], field)
