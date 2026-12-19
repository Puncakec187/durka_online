"""Visible defence, including the ten-card 7H timeout. Never opens a device."""

import io
import time
from itertools import permutations
from unittest import TestCase
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
from PIL import Image

import cards
import farm_once as once
import live
import live_phone
import live_turns as turns
import phone_link
import table_view as tv

LOGGED = ["TC", "?C", "JC", "QC", "9H", "?H", "JH", "6D", "8D", "JS"]


def canvas():
    a = np.full((999, 486, 3), (80, 114, 148), dtype=np.uint8)
    a[899:] = 232
    a[980:, 200:400] = (80, 114, 148)
    red = (240, 52, 52)
    for x in (318, 393, 455):
        a[913:959, x : x + 12] = red
    a[675:890, :] = 250
    return a


def jpeg():
    a = canvas()
    red = (240, 52, 52)
    for x in (35, 170, 307):
        if x == 170:
            cv.ellipse(a, (x, 734), (9, 18), 0, 0, 360, red, 4)
            cv.line(a, (x + 9, 734), (x + 9, 770), red, 4)
            cv.ellipse(a, (x, 768), (9, 14), 0, 0, 170, red, 4)
        else:
            a[715:785, x - 11 : x + 10] = red
        cv.circle(a, (x - 7, 805), 9, red, -1)
        cv.circle(a, (x + 7, 805), 9, red, -1)
        cv.fillPoly(a, [np.array([[x - 15, 809], [x + 15, 809], [x, 829]])], red)
    a[300:451, 205:296] = 255
    cv.polylines(a, [np.array([[212, 308], [222, 308], [214, 348]])], False, red, 2)
    cv.circle(a, (213, 357), 5, red, -1)
    cv.circle(a, (221, 357), 5, red, -1)
    cv.fillPoly(a, [np.array([[208, 358], [226, 358], [217, 371]])], red)
    buf = io.BytesIO()
    Image.fromarray(a).resize((1080, 2220)).save(buf, format="JPEG", quality=80)
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(tv, "_trump_and_stock", return_value=("S", False)),
    ):
        return tv.read_table(Image.open(buf))


def capture(
    hand=LOGGED,
    *,
    attack="7H",
    trump="S",
    shift=0,
    spacing=40,
    board_ok=True,
    action="take",
    blank=False,
):
    a = canvas()
    if blank:
        a[675:890, :] = (80, 114, 148)
    fan = [(14 + i * spacing + shift, 721, c) for i, c in enumerate(hand)]
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=(trump, False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(
            tv,
            "_read_board",
            return_value=([(210, 301, attack)], [[attack, None]], board_ok),
        ),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class VisibleDefence(TestCase):
    def test_jpeg_reads_both_cards_among_repeated_placeholders(self):
        a, b = jpeg(), jpeg()
        self.assertEqual(a["hand"], ["?H", "9H", "?H"])
        self.assertEqual(a["piles"], [["7H", None]])
        self.assertEqual(a["cover_cards"], ["9H"])
        self.assertNotIn("button", a)
        self.assertEqual(
            turns.confirm_defence(a, turns.turn(a), b),
            (*b["centers"]["9H"], *b["targets"]["7H"]),
        )

    def test_logged_hand_with_jitter_and_unrelated_ocr_changes(self):
        for spacing in (40, 33):
            a = capture(spacing=spacing)
            b = capture(
                ["TC", "??", "JC", "QC", "9H", "T?", "JH", "6D", "8D", "JS"],
                shift=2,
                spacing=spacing,
            )
            self.assertNotIn("button", a)
            self.assertNotIn("hand_gap", a)
            self.assertTrue(a["uncertain"])
            self.assertEqual(
                a["moves"],
                [{"kind": "cover", "target": "7H", "cards": ["9H", "JH", "JS"]}],
            )
            self.assertNotEqual(a["centers"]["9H"], b["centers"]["9H"])
            self.assertEqual(turns.defence_key(a), turns.defence_key(b))
            drag = turns.confirm_defence(a, turns.turn(a), b)
            self.assertEqual(drag, (*b["centers"]["9H"], *b["targets"]["7H"]))
            self.assertEqual(tv.cover_label(b, drag), "9♥ против 7♥")

    def test_missing_corner_elsewhere_does_not_hide_an_isolated_source(self):
        a = capture(["TC", "JC", "QC", "9H", "JH", "6D", "8D", "JS"], spacing=33)
        self.assertTrue(a["uncertain"])
        self.assertEqual(turns.turn(a), (*a["centers"]["9H"], *a["targets"]["7H"]))

    def test_unclear_board_source_or_button_does_not_allow_a_drag(self):
        for kwargs in (
            {"trump": "?"},
            {"attack": "?H"},
            {"attack": "9H"},
            {"board_ok": False},
            {"blank": True},
            {"spacing": 30},
            {"action": "wait"},
            {"action": "pass"},
            {"hand": LOGGED[:-1] + ["9H"]},
            {"hand": ["??", "?S", "?H"]},
            {"hand": ["??", "6H", "6D"]},
        ):
            with self.subTest(kwargs=kwargs):
                g = capture(**kwargs)
                self.assertIsNone(turns.turn(g))
                self.assertNotIn("button", g)

    def test_partial_never_taps_and_checks_every_card_pair(self):
        pack = [r + s for r in cards.RANKS for s in cards.SUITS]
        drag = (140, 1750, 440, 815)
        for trump in cards.SUITS:
            for card, attack in permutations(pack, 2):
                g = {
                    "phase": "table",
                    "action": "take",
                    "hand": ["??", card, "?H"],
                    "piles": [[attack, None]],
                    "trump": trump,
                    "uncertain": True,
                    "cover_only": True,
                    "centers": {card: list(drag[:2])},
                    "targets": {attack: list(drag[2:])},
                    "button": [204, 2104],
                    "moves": [],
                }
                expected = drag if cards.beats(card, attack, trump) else None
                self.assertEqual(turns.turn(g), expected, (card, attack, trump))

    def test_second_frame_must_prove_the_same_legal_drag(self):
        a = capture()
        drag = turns.turn(a)
        for b in (
            capture(shift=10),
            capture(attack="8H"),
            capture(trump="C"),
            capture(LOGGED[:4] + ["TH"] + LOGGED[5:]),
            {**a, "targets": {"7H": [730, 830]}},
            {**a, "cover_cards": ["?C", "9H"]},
            {**a, "cover_only": False},
            {**a, "targets": {}},
            {**a, "centers": {**a["centers"], "JH": a["centers"]["9H"]}},
        ):
            self.assertIsNone(turns.confirm_defence(a, drag, b))
        self.assertIsNone(turns.confirm_defence(a, (204, 2104), a))

    def test_multiple_targets_only_uncovered_attacks(self):
        a = capture()
        a.update(
            piles=[["6S", "8S"], ["7H", None], ["TH", None]],
            targets={"6S": [250, 810], "7H": [550, 810], "TH": [805, 810]},
        )
        self.assertEqual(turns.turn(a), (*a["centers"]["JH"], 805, 810))
        a["piles"][0] = ["6S", "8C"]
        self.assertIsNone(turns.turn(a))

    def test_reconnect_cannot_replay_drag_when_other_slots_change(self):
        a = capture()
        b = capture(["TC", "??", *LOGGED[2:]])
        link = phone_link.Link(lambda: True, Mock())
        link.lost()
        self.assertTrue(link.can_play(a))
        self.assertTrue(link.confirm(b))
        link.remember(b)
        link.lost()
        self.assertFalse(link.can_play(a))
        self.assertTrue(link.can_play(capture(attack="8H")))

    @patch("builtins.print")
    def test_trial_replays_stalled_turn_once(self, output):
        trial = object.__new__(once.SingleGame)
        trial.started = once.now()
        trial.verify = Mock()
        trial.send = Mock()
        trial.dealt = trial.locked = True
        trial.actions = trial.nframes = 0
        games = [capture(shift=i % 2) for i in range(13)]
        games.extend([{"phase": "profile"}] * 2)
        trial.frame = Mock(
            side_effect=[
                ({"frame": i, "game": g}, g.get("action"))
                for i, g in enumerate(games, 25)
            ]
        )
        with patch("farm_once.landmarks", side_effect=lambda a: (bool(a), a, None)):
            trial.loop()
        second = games[1]
        trial.send.assert_called_once_with(
            {"frame": 26, "game": second},
            (*second["centers"]["9H"], *second["targets"]["7H"]),
            "play",
        )
        output.assert_any_call("Защита видимой картой", "9♥ против 7♥", flush=True)

    def test_farm_after_a_connection_break(self):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        code = "DEVICE0001"
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
                     job,guard,status,baseline,started)
            VALUES(1,?,'…0001',1,1,4783,'table',100,'farm',0,'',4783,?)""",
            (live.identifier(code), live.now() - 50),
        )
        db.refs[1] = code
        db.info["vs"] = live.now()
        port = live_phone.Port(db, 1, code)
        port.phase = "playing"
        port.last = time.monotonic()
        port.control.action = Mock()
        port.control.task = Mock(return_value={"pending": False, "done": True})
        games = [capture(), capture(shift=1), capture(["TC", "??", *LOGGED[2:]])]
        port._capture = Mock(
            side_effect=[
                ({"frame": i, "game": g}, None, g) for i, g in enumerate(games, 25)
            ]
        )
        port.link.lost()
        with patch("live_phone.time.sleep"):
            port.tick()
            port.tick()
        port.control.action.assert_called_once()
        data = port.control.action.call_args.args[1]
        self.assertEqual((data["action"], data["frame"]), ("swipe", 26))
        self.assertEqual([data["x"], data["y"]], games[1]["centers"]["9H"])
        self.assertEqual([data["endX"], data["endY"]], games[1]["targets"]["7H"])
        self.assertFalse(port.link.interrupted)
        self.assertTrue(port.saw_hand)
