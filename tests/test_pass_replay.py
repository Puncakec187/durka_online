"""Replays of the three timeouts in games 31 and 32. No live device."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_parallel_replay import play
from test_recovery_turns import canvas, screen

import live_turns as turns
import strategy
import table_view as tv

PAIRS = [["JD", "7C"], ["JH", "TC"]]
BEFORE = ["8S", "TD", "QD", "9C", "KC", "AC"]
FAN = [
    (18, 738, "8S"),
    (100, 723, "QD"),
    (190, 713, "9C"),
    (271, 705, "KC"),
    (362, 698, "AC"),
]
QUEEN = ["KC", "AC", "QD", "9S", "JS", "AS"]
EXTRA = [
    (18, 738, "KC"),
    (55, 765, "??"),
    (100, 723, "AC"),
    (190, 713, "9S"),
    (271, 705, "JS"),
    (362, 698, "AS"),
]


def played(card, *, rejected=False):
    memory = strategy.TableMemory()
    for _ in range(2):
        state = (
            screen(BEFORE, PAIRS, "done", space=73)
            if card == "TD"
            else screen(QUEEN, [], "lead", trump="S", space=73)
        )
        memory.observe(state)
    point = turns.turn(state)
    assert point[:2] == tuple(state["centers"][card])
    memory.played(state, point, rejected=rejected)
    return memory


def extra(*, fan=EXTRA, action="pass", **kw):
    return screen(piles=[["QD", None]], action=action, fan=fan, trump="S", **kw)


def overlap(*, action="pass", fan=FAN, old="7C", broken=False):
    # Five measured corner locations. The last outline looks like two cards.
    a = canvas()
    for x in (54, 206):
        a[300:451, x : x + 91] = 255
        a[316:467, x + 32 : x + 123] = 255
    a[300:456, 345:450] = 255
    if broken:
        a[480:631, 165:256] = 255
    marks = [
        (64, 314, "JD"),
        (104, 331, old),
        (216, 315, "JH"),
        (241, 331, "TC"),
        (354, 313, "TD"),
    ]
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
        patch.object(tv, "_trump_and_stock", return_value=("C", False)),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class PassReplay(TestCase):
    def test_pass_after_throw_with_unread_outline(self):
        memory = played("TD")
        memory.observe(overlap(action="wait"))
        first, fresh = overlap(), overlap()
        for state in (first, fresh):
            self.assertEqual(state["piles"], [*PAIRS, ["TD", "??"]])
            self.assertIsNone(turns.turn(state))
            memory.observe(state)
            self.assertTrue(state["uncertain"])
            self.assertNotIn("centers", state)
            self.assertEqual(turns.turn(state), (204, 2104))
        play(first, fresh).assert_called_once_with("new", (204, 2104), "farm")
        self.assertNotIn("??", memory.known | memory.out | memory.pairs)

    def test_false_hand_index_after_queen(self):
        memory = played("QD")
        first, fresh = extra(), extra()
        for state in (first, fresh):
            self.assertIsNone(turns.turn(state))
            memory.observe(state)
            self.assertTrue(state["uncertain"])
            self.assertNotIn("centers", state)
            self.assertEqual(turns.turn(state), (204, 2104))
        play(first, fresh).assert_called_once_with("new", (204, 2104), "farm")
        memory.played(fresh, turns.turn(fresh))
        stale = extra()
        memory.observe(stale)
        self.assertIsNone(turns.turn(stale))

    def test_no_pass_without_same_confirmed_drag(self):
        for card, read in (("TD", overlap), ("QD", extra)):
            for mode in ("none", "rejected", "epoch", "stock", "out", "broken", "done"):
                with self.subTest(card=card, mode=mode):
                    m = (
                        strategy.TableMemory()
                        if mode == "none"
                        else played(card, rejected=mode == "rejected")
                    )
                    if mode == "out":
                        m.out.add(card)
                    for _ in range(2):
                        g = read(
                            action="done" if mode == "done" else "pass",
                            broken=mode == "broken",
                        )
                        if mode == "stock":
                            g["stock_empty"] = True
                        m.observe(g, epoch=int(mode == "epoch"))
                        self.assertIsNone(turns.turn(g))

    def test_other_readings_do_not_authorize_a_tap(self):
        for card, g in (
            ("TD", overlap(old="8C")),
            ("TD", overlap(fan=FAN[:-1])),
            ("QD", extra(fan=EXTRA[:2] + EXTRA[3:])),
            ("QD", extra(fan=[*EXTRA[:1], (55, 765, "Q?"), *EXTRA[2:]])),
            ("QD", extra(fan=[*EXTRA[:-1], (362, 698, "QS")])),
        ):
            m = played(card)
            m.observe(g)
            self.assertIsNone(turns.turn(g))

    def test_wrong_button_or_position_on_new_frame_cancels(self):
        m = played("TD")
        g = overlap()
        m.observe(g)
        self.assertIsNotNone(turns.turn(g))
        for fresh in (
            overlap(old="8C"),
            overlap(action="done"),
            overlap(action="wait"),
        ):
            m.observe(fresh)
            play(g, fresh).assert_not_called()

    def test_no_pass_if_we_can_add_a_card(self):
        m = strategy.TableMemory()
        before = screen(
            ["KC", "AC", "QD", "9S", "JS", "QS"], [], "lead", trump="S", space=73
        )
        m.observe(before)
        m.played(before, (*before["centers"]["QD"], 540, 960))
        g = extra(fan=[*EXTRA[:-1], (362, 698, "QS")])
        m.observe(g)
        self.assertIsNone(turns.turn(g))

    def test_only_same_position_and_fresh_tap_point(self):
        m = played("QD")
        first, fresh = extra(), extra()
        for g in (first, fresh):
            m.observe(g)
        fresh["pass_only"][1] += 2
        play(first, fresh).assert_called_once_with("new", (204, 2106), "farm")
        fresh["pass_only"][1] += 30
        play(first, fresh).assert_not_called()
        clean = extra(fan=[mark for mark in EXTRA if mark[2] != "??"])
        self.assertEqual(turns.throw_key(first), turns.throw_key(clean))
        play(first, clean).assert_not_called()


def endgame(*, spade=True, height=74):
    # Reconstruct the measured position (10, 18) in the 325px crop.
    a = canvas()
    mask = tv.np.zeros((74, 59), tv.np.uint8)
    if spade:
        points = [
            (29, 0),
            (55, 30),
            (58, 40),
            (56, 48),
            (50, 54),
            (42, 55),
            (32, 51),
            (35, 66),
            (43, 73),
            (15, 73),
            (23, 66),
            (26, 51),
            (16, 55),
            (8, 54),
            (2, 48),
            (0, 40),
            (3, 30),
        ]
        tv.cv.fillPoly(mask, [tv.np.array(points)], 1)
    else:
        mask[:] = 1
    mask = tv.cv.resize(mask, (59, height), interpolation=tv.cv.INTER_NEAREST)
    a[343 : 343 + height, 10:69][mask > 0] = 15
    a[300:451, 95:186] = 255
    a[300:451, 257:348] = 255
    fan = [
        (17, 737, "7C"),
        (89, 726, "AC"),
        (151, 715, "TH"),
        (231, 708, "9S"),
        (298, 703, "JS"),
        (374, 697, "AS"),
    ]
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=[(105, 308, "KH"), (267, 308, "KC")]),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class SpadeReplay(TestCase):
    def test_spade_59_by_74_with_two_kings(self):
        g, fresh = endgame(), endgame()
        self.assertEqual((g["trump"], g["stock_empty"]), ("S", True))
        self.assertFalse(g["uncertain"])
        point = turns.turn(g)
        self.assertEqual(point, (*g["centers"]["9S"], *g["targets"]["KH"]))
        self.assertEqual(turns.confirm_defence(g, point, fresh), point)
        play(g, fresh).assert_called_once_with("new", point, "farm")

    def test_second_king_changes_target_layout_before_drag(self):
        first = screen(
            ["7C", "AC", "TH", "9S", "JS", "AS"],
            [["KH", None]],
            "take",
            trump="S",
            space=73,
        )
        first["stock_empty"] = True
        self.assertIsNotNone(turns.turn(first))
        play(first, endgame()).assert_not_called()

    def test_large_ink_alone_is_not_a_trump(self):
        for state in (endgame(spade=False), endgame(height=85)):
            self.assertEqual(state["trump"], "?")
            self.assertIsNone(turns.turn(state))
