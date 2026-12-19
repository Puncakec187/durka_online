"""Replay the missing 7D after picking up QS, without a phone or account."""

import io
import time
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import cards
import farm_once as once
import live
import live_phone
import live_turns as turns
import strategy
import table_view as tv

NINE = ["6S", "7S", "9S", "7H", "8H", "AH", "7D", "9D", "TD"]
TEN = NINE[:3] + ["QS"] + NINE[3:]
GAP = TEN[:7] + ["?D"] + TEN[8:]
TAKE = (204, 2104)


def view(hand, attack="JD", action="take", *, shift=0, trump="C"):
    hand = list(hand)
    piles = [[attack, None]] if attack else []
    points = [[60 + 95 * i + shift, 1730] for i in range(len(hand))]
    gaps = [i for i, card in enumerate(hand) if "?" in card]
    state = {
        "phase": "table",
        "action": action,
        "uncertain": bool(gaps),
        "hand": hand,
        "piles": piles,
        "trump": trump,
        "stock_empty": False,
        "report": "Защита",
        "centers": {c: points[i] for i, c in enumerate(hand) if "?" not in c},
        "targets": {attack: [542, 874]} if attack else {},
        "moves": [] if gaps else cards.visible_moves(hand, piles, trump, action),
    }
    if len(gaps) == 1:
        i = gaps[0]
        state["hand_gap"] = {"index": i, "point": points[i], "button": list(TAKE)}
        if action == "take" and hand[i][1] != "?":
            state["cover_only"] = True
    elif not gaps:
        state["button"] = list(TAKE)
    return state


def events():
    return [
        view(NINE, "QS"),
        view(NINE, "QS"),
        view(NINE, "QS", "wait"),
        view(GAP),
        view(GAP),
        view(GAP),
    ]


def after_queen():
    memory = strategy.TableMemory()
    for _ in range(2):
        state = view(NINE, "QS")
        memory.observe(state)
    memory.hand.played(state, TAKE)
    return memory


class PlayLoops(TestCase):
    def test_trial(self):
        games = events() + [{"phase": "profile"}]
        trial = object.__new__(once.SingleGame)
        trial.verify = Mock()
        trial.send = Mock()
        trial.started = once.now()
        trial.dealt = trial.locked = True
        trial.nframes = trial.actions = 0
        trial.frame = Mock(
            side_effect=[
                ({"frame": n, "game": game}, game.get("action"))
                for n, game in enumerate(games, 20)
            ]
        )
        with (
            patch("farm_once.landmarks", side_effect=lambda a: (True, a, None)),
            patch("builtins.print"),
        ):
            trial.loop()
        self.assertEqual(
            [(c.args[0]["frame"], c.args[1]) for c in trial.send.call_args_list],
            [(21, TAKE), (24, TAKE)],
        )
        self.assertEqual(games[4]["restored_card"], "7D")

    def test_farm(self):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        code = "DEVICE0001"
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
                     job,guard,status,baseline,started)
            VALUES(1,?,'…0001',1,1,4883,'table',100,'farm',0,'',4883,?)""",
            (live.identifier(code), live.now() - 50),
        )
        db.refs[1] = code
        db.info["vs"] = live.now()
        port = live_phone.Port(db, 1, code)
        port.phase = "playing"
        port.saw_hand = True
        port.last = time.monotonic()
        port.control.action = Mock()
        port.control.task = Mock(return_value={"pending": False, "done": True})
        games = events()
        port._capture = Mock(
            side_effect=[
                ({"frame": n, "game": game}, None, game)
                for n, game in enumerate(games, 20)
            ]
        )
        with patch("live_phone.time.sleep"):
            for _ in range(4):
                port.tick()
        commands = [c.args[1] for c in port.control.action.call_args_list]
        self.assertEqual(
            [(c["frame"], c["action"], c["x"], c["y"]) for c in commands],
            [(21, "tap", *TAKE), (24, "tap", *TAKE)],
        )
        self.assertEqual(games[4]["restored_card"], "7D")
        self.assertIn("7♦", games[4]["report"])


class HandHistory(TestCase):
    def test_cover_with_shifted_card_uses_second_frame(self):
        memory = after_queen()
        a, b = view(GAP, "6D"), view(GAP, "6D", shift=3)
        memory.observe(a)
        memory.observe(b)
        self.assertEqual(a["hand"], TEN)
        self.assertEqual(a["moves"], view(TEN, "6D")["moves"])
        self.assertNotIn("cover_only", b)
        self.assertEqual(
            turns.confirm_defence(a, turns.turn(a), b),
            (60 + 95 * 7 + 3, 1730, 542, 874),
        )
        for changed in [view(GAP, "6D", shift=35), view(GAP, "8D"), view(GAP, "QD")]:
            memory.observe(changed)
            self.assertIsNone(turns.confirm_defence(a, turns.turn(a), changed))

    def test_restore_suit_then_confirm_visible_face_for_lead_and_throw(self):
        for action, attack, confirm in [
            ("lead", None, turns.confirm_lead),
            ("pass", "7C", turns.confirm_throw),
        ]:
            with self.subTest(action=action):
                memory = after_queen()
                a = view(TEN[:7] + ["7?"] + TEN[8:], attack, action)
                b = view(TEN, attack, action, shift=2)
                memory.observe(a)
                memory.observe(b)
                self.assertEqual(a["restored_card"], "7D")
                self.assertIsNotNone(turns.turn(b))
                self.assertEqual(confirm(a, turns.turn(a), b), turns.turn(b))
                self.assertIsNone(
                    confirm(a, turns.turn(a), view(TEN, attack, action, shift=30))
                )

    def test_one_sighting_and_repeated_unknowns_are_not_evidence(self):
        memory = strategy.TableMemory()
        memory.observe(view(TEN))
        for _ in range(5):
            g = view(GAP)
            memory.observe(g)
            self.assertTrue(g["uncertain"])
            self.assertIsNone(turns.turn(g))

    def test_no_blind_recovery(self):
        no_marker = view(GAP)
        no_marker.pop("hand_gap")
        no_point = view(GAP)
        no_point["hand_gap"].pop("point")
        shifted = view(GAP)
        shifted["hand_gap"]["point"] = [55, 1800]
        invalid = [
            no_marker,
            no_point,
            shifted,
            view(GAP, "7D"),
            view(GAP, "??"),
            view(GAP, trump="?"),
            view(GAP, trump="S"),
            view(GAP[:7] + ["?S"] + GAP[8:]),
            view(GAP[:7] + ["??"] + GAP[8:]),
            view(GAP[:2] + ["?S"] + GAP[3:]),
            view(GAP[:-1]),
            view(GAP + ["KD"]),
            view(GAP[:-1] + ["9D"]),
            view([GAP[1], GAP[0]] + GAP[2:]),
            view(["JS"] + GAP[1:]),
            view(NINE[:3] + ["?S"] + NINE[3:]),
        ]
        for g in invalid:
            with self.subTest(hand=g["hand"], attack=g["piles"]):
                after_queen().observe(g)
                self.assertNotIn("restored_card", g)
                self.assertTrue(g["uncertain"])

    def test_confirmed_extra_throw_while_taking(self):
        memory = after_queen()
        waiting = view(NINE, "QS", "wait")
        waiting["piles"].append(["QD", None])
        memory.observe(waiting)
        g = view(GAP + ["QD"])
        memory.observe(g)
        self.assertEqual(g["hand"], TEN + ["QD"])
        self.assertEqual(g["restored_card"], "7D")
        self.assertEqual(turns.turn(g), (*g["centers"]["QD"], 542, 874))

    def test_contradiction_on_board_invalidates_confirmation(self):
        memory = after_queen()
        memory.observe(view(GAP, "7D"))
        g = view(GAP)
        memory.observe(g)
        self.assertTrue(g["uncertain"])
        self.assertIsNone(turns.turn(g))

    def test_new_game_and_reconnect_drop_history(self):
        for state in [
            {"phase": "table", "action": "ready"},
            {"phase": "profile"},
            None,
        ]:
            memory = after_queen()
            if state:
                memory.observe(state)
            g = view(GAP)
            memory.observe(g, epoch=0 if state else 1)
            self.assertTrue(g["uncertain"])

    def test_swipe_cannot_restore_played_card_or_unseen_replacement(self):
        memory = strategy.TableMemory()
        for _ in range(2):
            clear = view(TEN, None, "lead")
            memory.observe(clear)
        memory.hand.played(clear, (*clear["centers"]["7D"], 540, 960))
        for g in [view(GAP), view(GAP[:7] + ["?D", "TD"], "8C")]:
            memory.observe(g)
            self.assertTrue(g["uncertain"])
        remaining = view(GAP[:7] + ["?D", "TD"], "7D", "pass")
        memory.observe(remaining)
        self.assertEqual(remaining["restored_card"], "9D")
        self.assertNotIn("7D", memory.hand.confirmed)

    def canvas(self):
        a = np.full((999, 486, 3), (80, 114, 148), dtype=np.uint8)
        a[899:] = 232
        a[980:, 200:400] = (80, 114, 148)
        a[675:890, :] = 250
        for x in (318, 393, 455):
            a[913:959, x : x + 12] = (240, 52, 52)
        return a

    def compressed_hand(self, damaged):
        # Scan the hand and attack from JPEG pixels, including the damaged rank.
        a = self.canvas()
        cv, red, black = tv.cv, (240, 52, 52), (10, 10, 10)
        for x, color, t in [(35, black, 0), (170, red, 1), (307, red, 2)]:
            if damaged and t == 1:
                a[715:785, x - 11 : x + 10] = color
            else:
                cv.polylines(
                    a,
                    [np.array([[x - 10, 715], [x + 8, 715], [x - 8, 782]])],
                    False,
                    color,
                    4,
                )
            if t == 2:
                cv.circle(a, (x - 7, 805), 9, color, -1)
                cv.circle(a, (x + 7, 805), 9, color, -1)
                cv.fillPoly(
                    a, [np.array([[x - 15, 809], [x + 15, 809], [x, 829]])], color
                )
            else:
                cv.fillPoly(
                    a,
                    [np.array([[x, 795], [x + 16, 813], [x, 831], [x - 16, 813]])],
                    color,
                )
        a[300:451, 205:296] = 255
        cv.line(a, (212, 308), (223, 308), red, 3)
        cv.line(a, (217, 310), (217, 348), red, 3)
        cv.fillPoly(
            a, [np.array([[217, 354], [226, 364], [217, 374], [208, 364]])], red
        )
        buf = io.BytesIO()
        Image.fromarray(a).resize((1080, 2220)).save(buf, format="JPEG", quality=80)
        with (
            patch.object(tv, "_button", return_value="take"),
            patch.object(tv, "_trump_and_stock", return_value=("C", False)),
        ):
            return tv.read_table(Image.open(buf))

    def test_jpeg_obscured_seven_of_diamonds(self):
        memory = strategy.TableMemory()
        for _ in range(2):
            g = self.compressed_hand(False)
            self.assertEqual(g["hand"], ["7S", "7D", "7H"])
            memory.observe(g)
        frames = []
        for _ in range(2):
            g = self.compressed_hand(True)
            self.assertEqual(g["piles"], [["AD", None]])
            self.assertEqual(g["hand"], ["7S", "?D", "7H"])
            self.assertIsNone(turns.turn(g))
            memory.observe(g)
            self.assertEqual(g["restored_card"], "7D")
            frames.append(g)
        a, b = frames
        self.assertEqual(turns.confirm_defence(a, turns.turn(a), b), TAKE)

    def test_only_sound_geometry_exposes_slot_to_memory(self):
        image = Image.fromarray(self.canvas()).resize((1080, 2220))
        for spacing, board_ok, eligible in (
            (40, True, True),
            (33, True, True),
            (31, True, False),
            (40, False, False),
            (33, False, False),
        ):
            with (
                patch.object(tv, "_button", return_value="take"),
                patch.object(tv, "_trump_and_stock", return_value=("C", False)),
                patch.object(
                    tv,
                    "_read_hand",
                    return_value=[
                        (14 + i * spacing, 721, c) for i, c in enumerate(GAP)
                    ],
                ),
                patch.object(
                    tv,
                    "_read_board",
                    return_value=([(210, 301, "JD")], [["JD", None]], board_ok),
                ),
            ):
                g = tv.read_table(image)
            self.assertTrue(g["uncertain"])
            self.assertIsNone(turns.turn(g))
            self.assertEqual("hand_gap" in g, eligible)
            if spacing < 36:
                self.assertNotIn("cover_only", g)
            after_queen().observe(g)
            if eligible:
                self.assertEqual(
                    g["centers"]["7D"],
                    [round((28 + 7 * spacing) / 0.45), round(774 / 0.45)],
                )
                self.assertEqual(turns.turn(g), TAKE)
            else:
                self.assertTrue(g["uncertain"])
