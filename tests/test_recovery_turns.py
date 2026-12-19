"""Replay the QH/7S stall and large fans without VSPhone or saved screenshots."""

import io
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import farm_once as once
import live_phone
import live_turns as turns
import strategy
import table_view as tv

LOGGED = ["8H", "JD", "AD", "AC"]
PAIRS = [["6D", "QD"], ["QH", "7S"]]
FAN = ["6S", "7S", "8S", "JH", "QH", "6D", "7D", "8D", "9D", "KD", "JC"]
GAPS = [*FAN[:7], "?D", "9D", "?D", "JC"]
DONE = (204, 2104)


def canvas():
    a = np.full((999, 486, 3), (80, 114, 148), dtype=np.uint8)
    a[899:] = 232
    a[980:, 200:400] = (80, 114, 148)
    a[675:890, :] = 250
    for x in (318, 393, 455):
        a[913:959, x : x + 12] = (240, 52, 52)
    return a


def screen(
    hand=LOGGED,
    piles=PAIRS,
    action="done",
    *,
    trump="C",
    space=None,
    shift=0,
    broken=False,
    fan=None,
):
    """Supply corner readings only. Detect the two physical piles from pixels."""
    a = canvas()
    marks = []
    for i, (attack, cover) in enumerate(piles):
        x = 95 + i * 162
        a[300:451, x : x + 91] = 255
        marks.append((x + 10, 308, attack))
        if cover is not None:
            a[316:467, x + 32 : x + 123] = 255
            marks.append((x + 42, 324, cover))
    if broken:
        a[480:631, 165:256] = 255
    if fan is None:
        gap = space or (33 if len(hand) >= 10 else 100)
        fan = [(14 + shift + gap * i, 721, c) for i, c in enumerate(hand)]
    im = Image.fromarray(a).resize((1080, 2220))
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_trump_and_stock", return_value=(trump, False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
    ):
        return tv.read_table(im)


def defence(hand=GAPS, attack="TD", **kw):
    return screen(hand, [[attack, None]], "take", **kw)


class ImpossibleSuit(TestCase):
    def test_jpeg_impossible_pair_from_pixels(self):
        # Hand-drawn corner marks. Both ranks and suits are read from JPEG.
        a = canvas()
        cv = tv.cv
        a[300:451, 205:296] = 255
        a[316:467, 237:328] = 255
        red = (240, 52, 52)
        x, y = 215, 308
        a[y : y + 38, x + 2 : x + 5] = a[y : y + 38, x + 9 : x + 12] = red
        a[y : y + 3, x + 2 : x + 12] = red
        a[y + 37 : y + 40, x : x + 14] = a[y + 40 : y + 42, x : x + 3] = a[
            y + 40 : y + 42, x + 11 : x + 14
        ] = red
        for u in (-4, 4):
            cv.circle(a, (x + 6 + u, y + 49), 5, red, -1)
        cv.fillPoly(
            a, [np.array([[x - 3, y + 50], [x + 15, y + 50], [x + 6, y + 63]])], red
        )
        black = (15, 15, 15)
        cv.polylines(
            a, [np.array([[247, 324], [257, 324], [249, 364]])], False, black, 2
        )
        cv.fillPoly(
            a,
            [
                np.array(
                    [
                        [252, 370],
                        [261, 380],
                        [260, 385],
                        [254, 385],
                        [256, 391],
                        [248, 391],
                        [250, 385],
                        [244, 385],
                        [243, 380],
                    ]
                )
            ],
            black,
        )
        buf = io.BytesIO()
        Image.fromarray(a).resize((1080, 2220)).save(buf, format="JPEG", quality=80)
        with Image.open(buf) as im:
            fan = [(14 + i * 100, 721, c) for i, c in enumerate(LOGGED)]
            with (
                patch.object(tv, "_button", return_value="done"),
                patch.object(tv, "_trump_and_stock", return_value=("C", False)),
                patch.object(tv, "_read_hand", return_value=fan),
            ):
                g = tv.read_table(im)
        self.assertEqual(g["suspect_cover"], "7S")
        self.assertEqual(g["throw_suits"], "C")
        self.assertEqual(turns.turn(g), DONE)

    def test_logged_pair_unique_same_ink_cover_and_memory(self):
        g = screen()
        self.assertTrue(g["uncertain"])
        self.assertEqual(g["piles"], [["6D", "QD"], ["QH", "7?"]])
        self.assertEqual(g["throw_suits"], "C")
        self.assertEqual(g["suspect_cover"], "7S")
        self.assertNotIn("targets", g)
        self.assertEqual(turns.turn(g), DONE)
        self.assertEqual(turns.confirm_throw(g, DONE, screen()), DONE)
        clear = screen(piles=[PAIRS[0], ["QH", "7C"]])
        self.assertEqual(turns.confirm_throw(g, DONE, clear), DONE)
        self.assertEqual(turns.throw_key(g), turns.throw_key(clear))
        mem = strategy.TableMemory()
        mem.observe(g)
        self.assertFalse(mem.pairs or mem.known or mem.out)
        mem.out.add("7C")
        later = screen()
        mem.observe(later)
        self.assertIsNone(turns.turn(later))
        self.assertIsNone(turns.confirm_throw(g, DONE, later))

    def test_do_not_guess_attack_or_change_colour_or_accept_two_errors(self):
        for g in (
            screen(broken=True),
            screen(trump="?"),
            screen(action="take"),
            screen(piles=[["6D", "QH"], ["KH", "7S"]]),
            screen(piles=[PAIRS[0], ["QH", "7D"]]),
            screen(piles=[PAIRS[0], ["QH", "QD"]]),
            screen(hand=["7C", "JD", "AD", "AC"]),
            screen(hand=["?H", "JD", "AD", "AC"]),
            screen(piles=[PAIRS[0], ["QH", None]]),
            screen(piles=[["6D", "7C"], ["QH", "7S"]]),
        ):
            self.assertNotIn("suspect_cover", g)
            self.assertIsNone(turns.turn(g), g)
        g = screen()
        changed = screen(piles=[PAIRS[0], ["QH", "8C"]], hand=["9H", "JD", "AD", "AC"])
        self.assertIsNone(turns.confirm_throw(g, DONE, changed))

    def test_possible_throw_is_not_lost(self):
        g = screen(hand=["7H", "JD", "AD", "AC"])
        drag = (*g["centers"]["7H"], *g["throw_target"])
        self.assertEqual(turns.turn(g), drag)
        self.assertEqual(turns.confirm_throw(g, drag, deepcopy(g)), drag)

    @patch("builtins.print")
    def test_both_loops_confirm_then_send_only_once_for_49_readings(self, _):
        g = screen()
        port = object.__new__(live_phone.Port)
        port.last_move = None
        port.status = Mock()
        port.act = Mock()
        port.read = Mock(return_value=("second", None, deepcopy(g)))
        for _ in range(48):
            port.play("initial", None, g, {"job": "farm", "started": 1})
        port.read.assert_called_once()
        port.act.assert_called_once_with("second", DONE, "farm")
        trial = object.__new__(once.SingleGame)
        trial.started = once.now()
        trial.nframes = trial.actions = 0
        trial.dealt = True
        trial.verify = Mock()
        trial.send = Mock()
        trial.frame = Mock(
            side_effect=[({"frame": i, "game": deepcopy(g)}, None) for i in range(49)]
            + [({"game": {"phase": "profile"}}, None)]
        )
        with patch("farm_once.landmarks", return_value=(True, "done", None)):
            trial.loop()
        trial.send.assert_called_once()
        self.assertEqual(trial.send.call_args.args[0]["frame"], 1)
        self.assertEqual(trial.send.call_args.args[1], DONE)


def memory():
    m = strategy.TableMemory()
    for _ in range(2):
        m.observe(defence(FAN))
    return m


class LargeFan(TestCase):
    def test_eleven_cards_restore_two_slots_only_for_defence(self):
        m = memory()
        self.assertEqual(m.hand.confirmed, set(FAN))
        a, b = defence(), defence(shift=2)
        for g in (a, b):
            m.observe(g)
            self.assertEqual(g["restored_sources"], ["8D", "KD"])
            self.assertTrue(g["uncertain"])
            self.assertTrue(g["cover_only"])
            self.assertNotIn("button", g)
        drag = turns.turn(a)
        self.assertEqual(drag, (*a["centers"]["KD"], *a["targets"]["TD"]))
        self.assertEqual(
            turns.confirm_defence(a, drag, b),
            (*b["centers"]["KD"], *b["targets"]["TD"]),
        )
        m.hand.played(b, turns.turn(b))
        after = defence()
        m.observe(after)
        self.assertNotIn("restored_sources", after)

    def test_no_inference_across_breaks_changes_or_insufficient_evidence(self):
        for g in (
            defence(space=30),
            defence(attack="KD"),
            defence([*GAPS[:7], "?H", *GAPS[8:]]),
            defence([GAPS[1], GAPS[0], *GAPS[2:]]),
            defence([*GAPS[:7], "??", *GAPS[8:]]),
            defence(GAPS[1:]),
        ):
            memory().observe(g)
            self.assertNotIn("restored_sources", g)
        m = memory()
        g = defence()
        m.observe(g, epoch=1)
        self.assertNotIn("restored_sources", g)
        m = strategy.TableMemory()
        m.observe(defence(FAN))
        g = defence()
        m.observe(g)
        self.assertNotIn("restored_sources", g)

    def test_one_extra_read_before_trumping_never_taps_take(self):
        m = strategy.TableMemory()
        a, b, c = defence(), defence(), defence()
        for g in (a, b, c):
            m.observe(g)
        self.assertIsNone(turns.turn(a))
        drag = (*b["centers"]["JC"], *b["targets"]["TD"])
        self.assertEqual(turns.confirm_defence(b, turns.turn(b), c), drag)
        clearer = defence(FAN)
        m.observe(clearer)
        self.assertIsNone(turns.confirm_defence(b, drag, clearer))
        self.assertEqual(turns.turn(clearer)[:2], tuple(clearer["centers"]["KD"]))
        visible = defence(attack="7D", hand=[*GAPS[:6], "6C", *GAPS[7:]])
        m.observe(visible)
        self.assertEqual(turns.turn(visible)[:2], tuple(visible["centers"]["9D"]))

    def test_no_take_and_no_shifted_drag_from_memory(self):
        m = memory()
        a, b = defence(), defence(shift=10)
        m.observe(a)
        m.observe(b)
        self.assertIsNone(turns.confirm_defence(a, turns.turn(a), b))
        no = defence(attack="AC")
        m.observe(no)
        self.assertIsNone(turns.turn(no))
        self.assertNotIn("button", no)

    def test_thresholds_must_agree_on_the_whole_hand(self):
        raw = [(14 + 33 * i, 721, c) for i, c in enumerate(GAPS)]

        def indices(cards):
            return [(14 + 33 * i, 62, c) for i, c in enumerate(cards)]

        a = np.zeros((999, 486, 3), np.uint8)
        good = indices(FAN)
        for other in ([], indices([*FAN[:9], "QD", "JC"]), indices(["KS", *FAN[1:]])):
            with patch.object(tv, "_read_hand", side_effect=[good, other]):
                self.assertEqual(tv._reread_large_hand(a, raw, 899), raw)
        with patch.object(tv, "_read_hand", side_effect=[good, good]):
            self.assertEqual(
                tv._reread_large_hand(a, raw, 899),
                [(x, y + 659, c) for x, y, c in good],
            )
