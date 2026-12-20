"""Reproduce the two blocked intervals in game 100 without phone traffic."""

import time
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from test_own_turns import view
from test_position_recovery import rescan
from test_recovery_turns import canvas, screen

import live
import live_phone
import live_turns as turns
import table_view as tv

PAIRS = [["7H", "9H"], ["7D", "9D"]]
HAND = ["KH", "AH", "7S"]


def game100(attack="9S", cover="8S"):
    a = canvas()
    for x, y, w, h in ((55, 299, 123, 182), (206, 304, 124, 176), (353, 303, 98, 184)):
        a[y : y + h, x : x + w] = 255
    marks = [
        (63, 314, "7H"),
        (94, 330, "9H"),
        (215, 315, "7D"),
        (245, 328, "9D"),
        (361, 314, attack),
        (393, 333, cover),
    ]
    fan = [(16, 737, "KH"), (164, 716, "AH"), (309, 705, "7S")]
    with (
        patch.object(tv, "_button", return_value="done"),
        patch.object(tv, "_trump_and_stock", return_value=("S", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class AttackSuit(TestCase):
    def setUp(self):
        self.raw = game100()
        self.read = game100("9C")

    def test_game100_restarts_after_wait_with_or_without_dropped_frame(self):
        for dropped in (False, True):
            with self.subTest(dropped=dropped):
                self.replay(dropped)

    def replay(self, dropped):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        db.info["vs"] = live.now()
        code = db.refs[1] = "DEVICE0001"
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
                    job,guard,baseline,started) VALUES(1,?,'0001',1,1,4800,'table',100,
                    'farm',0,4800,?)""",
            (live.identifier(code), live.now()),
        )
        port = live_phone.Port(db, 1, code)
        port.phase = "playing"
        port.saw_hand = True
        port.control.action = Mock()
        port.control.task = Mock(return_value={"pending": False, "done": True})
        for _ in range(2):
            g = view("9C KH AH 7S", PAIRS, "done", trump="S")
            port.memory.observe(g)
        port.link.remember(g)
        port.memory.played(g, (*g["centers"]["9C"], *g["throw_target"]))
        port.memory.observe(view("KH AH 7S", PAIRS + [["9S", None]], "wait", trump="S"))
        if dropped:
            port.link.lost()
        frames = []

        def capture():
            game = deepcopy(self.raw)
            port.last = time.monotonic()
            f = {"frame": len(frames) + 1, "game": game}
            frames.append(f)
            return f, object(), game

        port._capture = Mock(side_effect=capture)
        with (
            patch("live_phone.time.sleep"),
            patch.object(
                tv, "read_table", side_effect=lambda *a, **kw: deepcopy(self.read)
            ) as scan,
        ):
            port.tick()
        self.assertEqual(len(frames), 2)
        self.assertEqual(scan.call_count, 4)
        self.assertTrue(all(f["game"]["corrected_attack_suit"] for f in frames))
        self.assertEqual(frames[1]["game"]["piles"][-1], ["9C", "8S"])
        self.assertEqual(frames[1]["game"]["moves"], [{"kind": "add", "cards": ["7S"]}])
        port.control.action.assert_called_once_with(
            port.s, {"frame": 2, "confirm": True, "action": "tap", "x": 204, "y": 2104}
        )
        self.assertFalse(port.link.interrupted)
        self.assertFalse(db.phone(1)["guard"])

    def test_red_suit_and_different_rank(self):
        hand = ["KS", "AS", "7H"]
        raw = screen(hand, [["TD", "8D"]], "done", trump="D", space=142)
        read = screen(hand, [["TH", "8D"]], "done", trump="D", space=142)
        fixed = rescan(raw, read, attacks={"TH": None})
        self.assertTrue(fixed["corrected_attack_suit"])
        self.assertEqual(fixed["piles"], [["TH", "8D"]])

    def test_keep_block_on_conflicting_evidence(self):
        raw = self.raw
        self.assertIsNone(turns.turn(raw))
        for kw in (
            {"second": raw},
            {"second": game100("9C", "TS")},
            {"expected": {"KH", "AH", "6S"}},
            {"discarded": {"9C"}},
            {"attacks": {"9S": None}},
            {"attacks": {"9C": "TS"}},
            {"second": dict(self.read, stock_empty=True)},
            {"second": dict(self.read, centers={})},
        ):
            with self.subTest(kw=kw):
                self.assertIs(rescan(raw, deepcopy(self.read), **kw), raw)
        for changed in (
            game100("9D", "8S"),
            game100("TC", "8S"),
            game100("9C", "TS"),
            game100("9S", "TS"),
            dict(self.read, hand=HAND[::-1]),
            dict(self.read, piles=[["7H", "JH"], PAIRS[1], ["9C", "8S"]]),
        ):
            self.assertIs(rescan(raw, changed), raw)
        legal = game100("9S", "TS")
        with patch.object(tv, "read_table") as scan:
            self.assertIs(tv.recover_frame(object(), legal), legal)
            scan.assert_not_called()

    def test_fresh_frame_must_confirm_corrected_board(self):
        fixed = rescan(self.raw, deepcopy(self.read))
        action = turns.turn(fixed)
        self.assertEqual(action, (204, 2104))
        self.assertEqual(turns.confirm_throw(fixed, action, self.read), action)
        for other in (self.raw, game100("9C", "TS"), dict(self.read, uncertain=True)):
            self.assertIsNone(turns.confirm_throw(fixed, action, other))
