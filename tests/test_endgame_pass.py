"""Replay the endgame of game 76 with measured outlines and corners."""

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


def sent(*, count=2, rejected=False, empty=True):
    memory = strategy.TableMemory()
    for _ in range(count):
        state = view("7D KH AH", [["QD", "KD"], ["KS", "TH"]], trump="H")
        state["stock_empty"] = empty
        memory.observe(state)
    memory.played(state, (*state["centers"]["KH"], 540, 1180), rejected=rejected)
    return memory


def partial(*, stock=None, action="pass"):
    a = canvas()
    a[675:890] = (80, 114, 148)
    for x in (57, 265):
        a[685:875, x : x + 188] = 250
    for x, y, w, h in ((49, 300, 132, 181), (205, 299, 127, 187), (353, 306, 98, 179)):
        a[y : y + h, x : x + w] = 255
    marks = [
        (62, 315, "QD"),
        (95, 329, "KD"),
        (213, 312, "KS"),
        (245, 332, "TH"),
        (361, 317, "KH"),
    ]
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(
            tv, "_read_hand", return_value=[(78, 716, "7D"), (285, 700, "AH")]
        ),
        patch.object(tv, "_scan", return_value=marks),
        patch.object(tv, "_trump_and_stock", return_value=("?", stock)),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class EndgamePass(TestCase):
    def test_only_pass_after_the_confirmed_throw(self):
        m = sent()
        first, fresh = partial(), partial(stock=True)
        for g in (first, fresh):
            self.assertEqual(g["piles"], [["QD", "KD"], ["KS", "TH"], ["KH", "??"]])
            self.assertIsNone(turns.turn(g))
            m.observe(g)
            self.assertTrue(g["uncertain"])
            self.assertEqual((g["trump"], g["stock_empty"]), ("H", True))
            self.assertNotIn("centers", g)
            self.assertNotIn("button", g)
        fresh["pass_only"][1] += 1
        play(first, fresh).assert_called_once_with("new", (204, 2105), "farm")
        self.assertNotIn("??", m.known | m.out | m.pairs)
        m.played(fresh, turns.turn(fresh))
        stale = partial()
        m.observe(stale)
        self.assertIsNone(turns.turn(stale))

    def test_stale_unverified_or_conflicting_read_never_taps(self):
        template = partial()
        first = deepcopy(template)
        sent().observe(first)
        for m, g, epoch in (
            (sent(count=1), deepcopy(template), 0),
            (sent(rejected=True), deepcopy(template), 0),
            (sent(empty=False), deepcopy(template), 0),
            (sent(), deepcopy(template), 1),
            (sent(), partial(stock=False), 0),
            (sent(), partial(action="done"), 0),
            (sent(), {**template, "hand": ["7D", "QH"]}, 0),
            (
                sent(),
                {**template, "piles": [["QD", "KD"], ["KS", "JH"], ["KH", "??"]]},
                0,
            ),
        ):
            m.observe(g, epoch=epoch)
            self.assertIsNone(turns.turn(g))
            self.assertEqual(g["trump"], "?")
            self.assertIsNone(turns.confirm_throw(first, turns.turn(first), g))
