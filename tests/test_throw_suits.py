"""Reproduce the 9H / Q? stall without touching a device."""

import io
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import cards
import farm_once as once
import live_phone
import live_turns as turns
import phone_link
import strategy
import table_view as tv

cv = tv.cv


# Hand-drawn corner marks. The queen has a deliberately unreadable suit
# symbol, with its colour preserved. No phone screenshot is stored.
def frame(queen_red=True):
    a = np.full((999, 486, 3), (80, 114, 148), dtype=np.uint8)
    a[899:] = (232, 232, 232)
    a[980:, 200:400] = (80, 114, 148)
    red = (240, 52, 52)
    for x in (318, 393, 455):
        a[913:959, x : x + 12] = red
    a[675:890, :] = 250
    a[300:451, 205:296] = 255
    a[316:467, 237:328] = 255
    x, y = 215, 308
    cv.ellipse(a, (x + 6, y + 11), (5, 10), 0, 0, 360, red, 2)
    cv.line(a, (x + 11, y + 10), (x + 10, y + 34), red, 2)
    cv.ellipse(a, (x + 5, y + 32), (5, 6), 0, 5, 170, red, 2)
    for u in (-4, 4):
        cv.circle(a, (x + 6 + u, y + 49), 5, red, -1)
    cv.fillPoly(
        a, [np.array([[x - 3, y + 50], [x + 15, y + 50], [x + 6, y + 63]])], red
    )
    x, y = 247, 324
    color = red if queen_red else (20, 20, 20)
    a[y : y + 38, x + 2 : x + 5] = a[y : y + 38, x + 9 : x + 12] = color
    a[y : y + 3, x + 2 : x + 12] = color
    a[y + 37 : y + 40, x : x + 14] = a[y + 40 : y + 42, x : x + 3] = a[
        y + 40 : y + 42, x + 11 : x + 14
    ] = color
    a[y + 45 : y + 63, x - 2 : x + 16] = color
    return a


HAND = ["AC", "7S", "9S", "TS", "KS"]


def capture(queen_red=True, *, hand=HAND, action="done", broken=False):
    a = frame(queen_red)
    if broken:
        a[300:451, 70:160] = 255  # unaccounted-for physical pile
    buf = io.BytesIO()
    Image.fromarray(a).resize((1080, 2220)).save(buf, format="JPEG", quality=80)
    fan = [(14 + 81 * i, 721, c) for i, c in enumerate(hand)]
    # Only the hand, button and trump are supplied from the log.
    # Scan both table corners and their physical overlap from JPEG pixels.
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=("S", False)),
        patch.object(tv, "_read_hand", return_value=fan),
    ):
        return tv.read_table(Image.open(buf))


class ThrowSuits(TestCase):
    def test_conflicting_rank_or_ink_on_reread_blocks_action(self):
        for conflict in ("KH", "QS"):
            first = [(214, 308, "9H"), (247, 324, "Q?")]
            retry = [(214, 138, "9H"), (247, 154, conflict)]

            def scan(*args, ink=None, first=first, retry=retry):
                if ink is not None:
                    ink[247, 324] = "DH"
                    return first
                return retry

            with patch.object(tv, "_scan", side_effect=scan):
                state = capture()
            self.assertNotIn("throw_suits", state)
            self.assertIsNone(turns.turn(state))

    def test_jpeg_reads_both_ink_colours_and_conserves_nine(self):
        for red, expected in ((True, "H"), (False, "S")):
            state = capture(red)
            self.assertEqual(state["piles"], [["9H", "Q?"]])
            self.assertTrue(state["uncertain"])
            self.assertEqual(state["throw_suits"], expected)
            self.assertEqual(state["moves"], [{"kind": "add", "cards": ["9S"]}])
            self.assertEqual(turns.turn(state), (204, 2104))
            self.assertNotIn("targets", state)
            memory = strategy.TableMemory()
            memory.observe(state)
            self.assertFalse(memory.pairs or memory.out or memory.known)

    def test_ordinary_nine_and_queen_are_played(self):
        for label in turns.THROW_ACTIONS:
            for card in ("9D", "QC"):
                g = capture(hand=["AC", "7S", card, "TS", "KS"], action=label)
                self.assertEqual(
                    turns.turn(g), (*g["centers"][card], *g["throw_target"])
                )
                self.assertIsNone(turns.turn({**g, "throw_target": None}))
            blank = capture(hand=["AC", "7S", "8S", "TS", "KS"], action=label)
            self.assertEqual(turns.turn(blank), (204, 2104))

    def test_one_unknown_suit_only_with_complete_geometry(self):
        for g in (
            capture(broken=True),
            capture(hand=["AC", "7S", "TS", "TS", "KS"]),
            capture(hand=["AC", "7S", "?S", "TS", "KS"]),
            capture(action="take"),
        ):
            self.assertNotIn("throw_suits", g)
            self.assertIsNone(turns.turn(g))
        state = capture()
        for edit in [
            {"piles": [["9H", "??"]]},
            {"piles": [["9?", "QH"]]},
            {"piles": [["9H", "Q?"], ["8C", "T?"]]},
            {"piles": [["9H", "Q?"], ["9D", None]]},
            {"piles": [["9H", "6?"]]},
            {"piles": [["9H", "Q?"], ["9D", "7D"]]},
            {"piles": [["9H", "Q?"], ["9H", "KH"]]},
            {"centers": {}},
            {"throw_suits": ""},
            {"throw_suits": "C"},
            {"trump": "?"},
            {"stock_empty": None},
            {"action": "ready"},
            {"action": "lead"},
            {"action": "take"},
            {"action": "wait"},
        ]:
            self.assertIsNone(turns.turn({**state, **edit}), edit)

    def test_agreement_required_when_two_suits_are_legal(self):
        g = {**capture(), "throw_suits": "HS"}
        self.assertEqual(cards.cover_suits(HAND, g["piles"], "S"), "HS")
        self.assertEqual(turns.turn(g), (204, 2104))
        with patch("strategy.throw_in", side_effect=[None, "9S"]):
            self.assertIsNone(turns.turn(g))
        self.assertEqual(cards.cover_suits(["QH"], g["piles"], "S"), "S")
        self.assertEqual(cards.cover_suits(["QH", "QS"], g["piles"], "S"), "")
        self.assertEqual(cards.cover_suits(["KS"], [["9H", "Q?"]], "D", "DH"), "DH")

    def test_two_frames_accept_only_compatible_covers(self):
        g = capture()
        move = turns.turn(g)
        clear = {
            **g,
            "uncertain": False,
            "piles": [["9H", "QH"]],
            "button": [205, 2105],
        }
        clear.pop("throw_suits")
        self.assertEqual(turns.confirm_throw(g, move, clear), (205, 2105))
        self.assertEqual(turns.confirm_throw(clear, (205, 2105), g), move)
        self.assertEqual(turns.throw_key(g), turns.throw_key(clear))
        for changed in [
            capture(False),
            {**clear, "piles": [["9H", "QS"]]},
            {**g, "button": [270, 2105]},
            {**g, "action": "pass"},
            {**g, "stock_empty": True},
            {**g, "piles": [["9H", "K?"]]},
        ]:
            self.assertIsNone(turns.confirm_throw(g, move, changed))
        self.assertIsNone(
            turns.confirm_throw(clear, (205, 2105), {**clear, "piles": [["9H", "QS"]]})
        )

    @patch("builtins.print")
    def test_replay_both_loops_send_once_on_second_frame(self, _print):
        g = capture()
        clear = {**g, "uncertain": False, "piles": [["9H", "QH"]]}
        clear.pop("throw_suits")
        trial = object.__new__(once.SingleGame)
        trial.started = once.now()
        trial.nframes = trial.actions = 0
        trial.dealt = True
        trial.verify = Mock()
        trial.send = Mock()
        states = [g, g, clear, g, {"phase": "profile"}]
        trial.frame = Mock(
            side_effect=[
                ({"game": dict(state), "frame": i}, None)
                for i, state in enumerate(states)
            ]
        )
        with patch("farm_once.landmarks", return_value=(True, "done", None)):
            trial.loop()
        trial.send.assert_called_once()
        self.assertEqual(trial.send.call_args.args[0]["frame"], 1)
        self.assertEqual(trial.send.call_args.args[1], (204, 2104))
        port = object.__new__(live_phone.Port)
        port.last_move = None
        port.status = Mock()
        port.act = Mock()
        port.read = Mock(return_value=("second", None, g))
        for game in (g, clear, g):
            port.play("initial", None, game, {"job": "farm", "started": 1})
        port.act.assert_called_once_with("second", (204, 2104), "farm")

    def test_reconnection_never_repeats_a_throw_when_suit_resolves(self):
        g = capture()
        link = phone_link.Link(lambda: True, Mock())
        link.lost()
        self.assertFalse(link.can_play({**g, "throw_suits": ""}))
        self.assertTrue(link.can_play(g))
        self.assertTrue(link.confirm(g))
        link.remember(g)
        link.lost()
        self.assertFalse(
            link.can_play({**g, "uncertain": False, "piles": [["9H", "QH"]]})
        )
