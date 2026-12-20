"""Replay the extra index in game 101. No device or network access."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import canvas

import live
import live_phone
import live_turns as turns
import table_view as tv

HAND = ["TC", "QC", "TD", "AD"]
PAIRS = [["8H", "JH"], ["JS", "6D"]]
MARK = (214, 355, "??")


def frame(extra=MARK, *, hand=HAND, pairs=PAIRS, action="done", broken=False):
    a = canvas()
    a[303:485, 138:260] = 255
    a[297:479, 273:401] = 255
    if broken:
        a[193:355, 54:131] = 255
    positions = [(146, 313), (173, 330), (281, 313), (316, 327)]
    marks = [
        (x, y, c)
        for (x, y), c in zip(positions, [c for pair in pairs for c in pair])
        if c
    ]
    if extra:
        marks.append(extra)
    fan = list(zip([8, 123, 224, 343], [739, 721, 708, 700], hand))
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=("D", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(
            tv,
            "_scan",
            side_effect=lambda layers, start, *args, **kw: (
                sorted(marks) if start else []
            ),
        ),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


def retry(raw, first, second, **kw):
    options = {"trump": "D", "expected": set(HAND), "confirmed_pairs": {("8H", "JH")}}
    with patch.object(tv, "read_table", side_effect=[first, second]):
        return tv.recover_frame(object(), raw, **{**options, **kw})


class ObscuredDone(TestCase):
    def setUp(self):
        self.raw = frame()
        self.clean = frame(None)

    def test_game101_one_tap_only_after_second_independent_capture(self):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        code = db.refs[4] = "DEVICE0004"
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,job,started,stake,phase)
                  VALUES(4,?,'0004',1,1,'farm',123,100,'table')""",
            (live.identifier(code),),
        )
        p = live_phone.Port(db, 4, code)
        p.phase = "playing"
        p.act = Mock()
        for _ in range(2):
            before = view("JS TC QC TD AD", [PAIRS[0]], "done", trump="D")
            p.memory.observe(before)
        p.memory.played(before, (*before["centers"]["JS"], *before["throw_target"]))
        wait = view(
            "TC QC TD AD", [["??", None], ["8H", None], ["JS", None]], "wait", trump="D"
        )
        p.memory.observe(dict(wait, uncertain=True))
        self.assertEqual(self.raw["issue"], "transition")
        self.assertIsNone(turns.turn(self.raw))
        frames = []
        for n in (1, 2):
            g = deepcopy(self.raw)
            frames.append(({"frame": n, "game": g}, object(), g))
        p.capture = Mock(side_effect=frames)
        with patch.object(
            tv, "read_table", side_effect=[deepcopy(self.clean) for _ in range(4)]
        ) as scan:
            f, im, g = p.read()
            self.assertTrue(g["uncertain"])
            self.assertEqual(g["piles"], PAIRS)
            self.assertEqual(g["done_only"], [204, 2104])
            self.assertNotIn("centers", g)
            self.assertNotIn("button", g)
            p.act.assert_not_called()
            p.play(f, im, g, db.phone(4))
        self.assertEqual(scan.call_count, 4)
        p.act.assert_called_once_with(frames[1][0], (204, 2104), "farm")
        self.assertEqual(p.memory.own.board.confirmed, {"8H", "JH"})
        self.assertEqual(p.memory.own.board.layout, {"8H": "JH"})

    def test_real_transition_possible_throw_or_untrusted_mark_never_taps(self):
        for g in (
            frame(None, pairs=[["8H", None], PAIRS[1]]),
            frame((214, 355, "?S")),
            frame((214, 355, "7S")),
            frame((213, 330, "??")),
            frame((55, 380, "??")),
            frame(hand=["8C", *HAND[1:]]),
            frame(broken=True),
            frame(pairs=[["8H", "7H"], PAIRS[1]]),
            frame(action="wait"),
        ):
            self.assertNotIn("pair_check", g)
            self.assertNotIn("done_only", g)
            self.assertIsNone(turns.turn(g))

    def test_reject_stale_history_or_disagreement(self):
        for kw in (
            {"trump": "C"},
            {"expected": None},
            {"expected": {"8C", *HAND[1:]}},
            {"confirmed_pairs": set()},
            {"confirmed_pairs": {("8H", "QH")}},
            {"confirmed_pairs": {("8H", "JH"), ("JS", "KS")}},
            {"discarded": {"6D"}},
        ):
            self.assertIs(retry(self.raw, self.clean, self.clean, **kw), self.raw)
        for changed in (
            None,
            self.raw,
            dict(self.clean, action="wait"),
            dict(self.clean, stock_empty=True),
            dict(self.clean, piles=[["8H", "QH"], PAIRS[1]]),
            dict(self.clean, button=[300, 2104]),
            dict(self.clean, hand=HAND[::-1]),
            dict(self.clean, moves=[{"kind": "add"}]),
        ):
            self.assertIs(retry(self.raw, self.clean, changed), self.raw)

    def test_fresh_frame_may_be_clean_but_cannot_change_pairs(self):
        fixed = retry(self.raw, self.clean, self.clean)
        play(fixed, self.clean).assert_called_once_with("new", (204, 2104), "farm")
        play(self.clean, fixed).assert_called_once_with("new", (204, 2104), "farm")
        play(fixed, self.raw).assert_not_called()
        play(fixed, frame(None, pairs=[["8H", "QH"], PAIRS[1]])).assert_not_called()

    def test_other_ranks_and_second_pair(self):
        pairs = [["8H", "KH"], ["KS", "7D"]]
        raw = frame((353, 358, "??"), pairs=pairs)
        clean = frame(None, pairs=pairs)
        fixed = retry(raw, clean, clean, confirmed_pairs={("KS", "7D")})
        self.assertEqual(turns.turn(fixed), (204, 2104))
