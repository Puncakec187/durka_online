"""Observed QH/JH overlap and unaccepted gestures. No device or network."""

import time
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

import cards
import farm_once as once
import live
import live_phone
import live_turns as turns
import phone_link
import strategy
import turn_history
import vsphone

QUEEN = [["QS", "KS"]]
UNCOVERED = [*QUEEN, ["QH", None]]
FAULT = [*QUEEN, ["JH", "KC"]]
COVERED = [*QUEEN, ["QH", "KC"]]
HAND = "JS AH 9D JC"
BUTTON = (204, 2104)


def view(hand=HAND, piles=FAULT, action="done", *, shift=0, trump="C"):
    hand = hand.split()
    return {
        "phase": "table",
        "action": action,
        "hand": hand,
        "piles": deepcopy(piles),
        "trump": trump,
        "stock_empty": False,
        "uncertain": False,
        "report": action,
        "moves": cards.visible_moves(hand, piles, trump, action),
        "centers": {c: [60 + 110 * i + shift, 1730] for i, c in enumerate(hand)},
        "targets": {a: [340 + 170 * i, 885] for i, (a, _) in enumerate(piles)},
        "button": list(BUTTON),
        "throw_target": [805, 960],
    }


def queen():
    return view("JS QH AH 9D JC", QUEEN)


def waiting():
    return view(piles=UNCOVERED, action="wait")


def confirmed():
    m = strategy.TableMemory()
    for _ in range(2):
        g = queen()
        m.observe(g)
    m.played(g, turns.turn(g))
    for _ in range(2):
        m.observe(waiting())
    return m


class CardHistory(TestCase):
    def test_inserting_a_new_throw_keeps_an_earlier_covered_queen(self):
        m = strategy.TableMemory()
        start = view("JS QH AH 9D KH JC", QUEEN)
        m.observe(start)
        m.played(start, (*start["centers"]["QH"], 805, 960))
        for _ in range(2):
            m.observe(view("JS AH 9D KH JC", UNCOVERED, "wait"))
        for _ in range(2):
            covered = view("JS AH 9D KH JC", FAULT)
            m.observe(covered)
        self.assertEqual(covered["piles"], COVERED)
        self.assertEqual(turns.turn(covered)[:2], tuple(covered["centers"]["KH"]))
        m.played(covered, turns.turn(covered))
        for _ in range(2):
            added = view(piles=[["KH", None], *FAULT], action="wait")
            m.observe(added)
            self.assertEqual(added["piles"], [["KH", None], *COVERED])
        self.assertTrue({"KH", "QH"} <= m.own.confirmed)
        g = view(piles=[["KH", "AC"], *FAULT])
        m.observe(g)
        self.assertEqual(g["piles"], [["KH", "AC"], *COVERED])
        # Ace of clubs makes the ace of hearts a legal throw, not the jack.
        self.assertEqual(turns.turn(g), (*g["centers"]["AH"], 805, 960))

    def test_recalled_defence_survives_another_attack(self):
        m = strategy.TableMemory()
        initial = view("8D 9D JC", [["6D", None]], "take")
        m.observe(initial)
        m.played(initial, turns.turn(initial))
        for _ in range(2):
            m.observe(view("9D JC", [["6D", "8D"]], "wait"))
        g = view("9D JC", [["7D", None], ["6D", "QD"]], "take")
        m.observe(g)
        self.assertEqual(g["piles"], [["7D", None], ["6D", "8D"]])
        self.assertEqual(turns.turn(g), (*g["centers"]["9D"], *g["targets"]["7D"]))

    def test_exact_overlap_keeps_queen_and_does_not_throw_jack(self):
        m = confirmed()
        self.assertIn("QH", m.own.confirmed)
        a, b = view(), view()
        for g in (a, b):
            m.observe(g)
            self.assertEqual(g["piles"], COVERED)
            self.assertEqual(g["own_card"], "QH")
            self.assertNotIn("JH", g["targets"])
            self.assertIn("QH", g["targets"])
            self.assertEqual(g["moves"], [])
        self.assertNotIn("JH", m.pairs)
        self.assertIn("QH", m.pairs)
        self.assertEqual(turns.confirm_throw(a, turns.turn(a), b), BUTTON)

    def test_a_sent_gesture_and_one_read_are_not_proof(self):
        m = strategy.TableMemory()
        g = queen()
        m.observe(g)
        m.played(g, turns.turn(g))
        self.assertNotIn("QH", m.own.confirmed)
        m.observe(waiting())
        fault = view()
        m.observe(fault)
        self.assertNotIn("own_card", fault)
        self.assertNotIn("QH", m.own.confirmed)

    def test_no_override_if_anchor_hand_suit_legality_or_epoch_changes(self):
        for g in (
            view(piles=[["9S", "KS"], ["JH", "KC"]]),
            view(hand="JS AH 8D JC"),
            view(piles=[*QUEEN, ["JD", "KC"]]),
            view(piles=[*QUEEN, ["JH", "QH"]]),
            view(piles=[*QUEEN, ["JH", None]], action="pass"),
            view(trump="S"),
            {**view(), "uncertain": True},
        ):
            confirmed().observe(g)
            self.assertNotIn("own_card", g)
        for reset in (
            {"phase": "profile"},
            {"phase": "table", "action": "ready"},
            waiting(),
        ):
            m = confirmed()
            m.observe(reset, epoch=1)
            g = view()
            m.observe(g, epoch=1)
            self.assertNotIn("own_card", g)
            self.assertFalse(m.own.confirmed)
        m = confirmed()
        m.observe(view(piles=[], action="wait"))
        g = view()
        m.observe(g)
        self.assertNotIn("own_card", g)

    def test_opening_and_defence_are_both_remembered(self):
        for before, after, wrong, card in [
            (
                view("8D KC", [], "lead"),
                view("KC", [["8D", None]], "wait"),
                view("KC", [["9D", "JD"]]),
                "8D",
            ),
            (
                view("8D KC", [["6D", None]], "take"),
                view("KC", [["6D", "8D"]], "wait"),
                view("KC", [["6D", "9D"]], "wait"),
                "8D",
            ),
        ]:
            m = strategy.TableMemory()
            m.observe(before)
            m.played(before, turns.turn(before))
            for _ in range(2):
                m.observe(deepcopy(after))
            self.assertIn(card, m.own.confirmed)
            m.observe(wrong)
            self.assertEqual(wrong["own_card"], card)


class Rejected(TestCase):
    def setUp(self):
        fake = patch("turn_history.time")
        self.addCleanup(fake.stop)
        self.clock = fake.start().monotonic
        self.clock.return_value = 100
        self.memory = strategy.TableMemory()

    def send(self, g):
        self.memory.observe(g)
        self.memory.played(g, turns.turn(g))

    def test_only_stable_unaccepted_throw_can_be_replanned(self):
        self.send(view())
        self.assertNotIn("JS", self.memory.own.confirmed)
        for t in (101, 102, 103.9):
            self.clock.return_value = t
            self.memory.observe(view())
            self.assertTrue(self.memory.own.waiting)
        self.clock.return_value = 105
        self.memory.observe({**view(), "uncertain": True})
        self.memory.observe(view())
        self.assertTrue(self.memory.own.waiting)
        first, second = view(), view()
        self.memory.observe(first)
        self.memory.observe(second)
        self.assertEqual(first["rejected_card"], "JS")
        self.assertIsNone(self.memory.hand.expected)
        self.assertEqual(turns.confirm_throw(first, turns.turn(first), second), BUTTON)
        self.assertIsNone(turns.confirm_throw(first, BUTTON, view()))
        self.memory.played(second, BUTTON)
        self.assertIsNone(self.memory.own.pending)

    def test_changed_cards_and_disconnect_cancel_pending_recovery(self):
        self.send(view())
        self.clock.return_value = 120
        self.memory.observe(view())
        changed = view(piles=COVERED)
        self.memory.observe(changed)
        self.assertNotIn("replan", changed)
        self.assertIsNone(self.memory.own.pending)
        self.send(view())
        self.clock.return_value = 140
        for _ in range(3):
            g = view()
            self.memory.observe(g, epoch=1)
            self.assertNotIn("replan", g)

    def test_second_failed_throw_can_only_finish(self):
        def board():
            return view("JS 9D QD AH", [["9S", "KS"], ["JH", "QH"]])

        self.send(board())
        self.clock.return_value += 5
        a, b = board(), board()
        self.memory.observe(a)
        self.memory.observe(b)
        other = turns.turn(b)
        self.assertEqual(len(other), 4)
        self.assertNotEqual(other[:2], tuple(b["centers"][b["rejected_card"]]))
        self.memory.played(b, other)
        self.clock.return_value += 6
        self.memory.observe(board())
        end = board()
        self.memory.observe(end)
        self.assertEqual(end["replan"], 2)
        self.assertEqual(turns.turn(end), BUTTON)

    def test_defence_and_lead_recheck_once_with_fresh_coordinates(self):
        for label, piles in [("take", [["6D", None]]), ("lead", [])]:
            m = strategy.TableMemory()

            def board(shift=0, label=label, piles=piles):
                return view("7D 8D JC", piles, label, shift=shift)

            g = board()
            m.observe(g)
            initial = turns.turn(g)
            m.played(g, initial)
            self.clock.return_value += 6
            m.observe(board())
            a, b = board(1), board(4)
            m.observe(a)
            m.observe(b)
            confirm = turns.confirm_lead if label == "lead" else turns.confirm_defence
            pt = confirm(a, turns.turn(a), b)
            self.assertNotEqual(pt[:2], initial[:2])
            self.assertIn(list(pt[:2]), [b["centers"]["7D"], b["centers"]["8D"]])
            m.played(b, pt)
            self.clock.return_value += 10
            for _ in range(5):
                m.observe(board())
                self.assertTrue(m.own.waiting)

    def test_partial_defence_and_taps_are_not_replayed(self):
        for g in (
            {
                **view("7D", [["6D", None]], "take"),
                "uncertain": True,
                "cover_only": True,
                "cover_cards": ["7D"],
            },
            view(piles=COVERED),
        ):
            self.send(g)
            self.clock.return_value += 30
            for _ in range(4):
                later = deepcopy(g)
                self.memory.observe(later)
                self.assertNotIn("replan", later)


class PlayLoops(TestCase):
    def automatic(self):
        db = live.Live(":memory:")
        self.addCleanup(db.db.close)
        code = "DEVICE0001"
        db.sql(
            """INSERT INTO phones(id,key,suffix,online,enabled,balance,phase,stake,
        job,guard,status,baseline,started) VALUES(1,?,'…0001',1,1,4675,'table',100,
        'farm',0,'',4675,?)""",
            (live.identifier(code), live.now() - 50),
        )
        db.refs[1] = code
        db.info["vs"] = live.now()
        port = live_phone.Port(db, 1, code)
        port.phase = "playing"
        port.last = time.monotonic()
        port.control.action = Mock()
        port.control.task = Mock(return_value={"pending": False, "done": True})
        return port

    @patch("live_phone.time.sleep")
    def test_device_rejection_does_not_confirm_a_play_or_halt_the_game(self, _):
        p = self.automatic()
        p.control.task.side_effect = [
            {"pending": False, "done": False, "rejected": True},
            {"pending": False, "done": True},
        ]
        frames = [view() for _ in range(5)]
        p._capture = Mock(
            side_effect=[
                ({"frame": i, "game": g}, None, g) for i, g in enumerate(frames)
            ]
        )
        p.tick()
        self.assertTrue(p.memory.own.pending.rejected)
        self.assertIsNone(p.memory.hand.expected)
        p.memory.own.pending.sent -= 8
        p.tick()
        p.tick()
        self.assertEqual(
            [x.args[1]["action"] for x in p.control.action.call_args_list],
            ["swipe", "tap"],
        )
        self.assertFalse(p.memory.own.confirmed)
        self.assertFalse(p.db.phone(1)["guard"])

    @patch("phone_link.time.sleep")
    def test_partial_execution_timeout_or_non_game_command_cannot_replan(self, _):
        for statuses in [(-1, -1), (-1, -3), (3, -1), (-2, -1), (-4, -4)]:
            response = [
                {"taskId": i, "taskStatus": status, "padCode": "phone"}
                for i, status in enumerate(statuses, 1)
            ]
            controller = vsphone.Controller(Mock(return_value=response), Mock())
            reply = controller.task(
                {"code": "phone", "task": ({1, 2}, time.monotonic())}
            )
            query = Mock(return_value=reply)
            link = phone_link.Link(lambda: True, Mock())
            with self.assertRaises(phone_link.Disconnected):
                link.wait_task(query, 0.65)
            if statuses in [(-1, -1), (-1, -3)]:
                self.assertIs(link.wait_task(query, 0.65, card_drag=True), False)
            else:
                with self.assertRaises(phone_link.Disconnected):
                    link.wait_task(query, 0.65, card_drag=True)

    @patch("live_phone.time.sleep")
    def test_background_remembers_and_sends_only_one_done(self, _):
        p = self.automatic()
        frames = [
            queen(),
            queen(),
            waiting(),
            waiting(),
            waiting(),
            view(action="wait"),
            view(),
            view(),
            view(),
        ]
        p._capture = Mock(
            side_effect=[
                ({"frame": i, "game": g}, None, g) for i, g in enumerate(frames)
            ]
        )
        for _ in range(7):
            p.tick()
        calls = [c.args[1] for c in p.control.action.call_args_list]
        self.assertEqual(
            [(c["action"], c["frame"]) for c in calls], [("swipe", 1), ("tap", 7)]
        )
        self.assertEqual(calls[0]["x"], queen()["centers"]["QH"][0])
        self.assertEqual((calls[1]["x"], calls[1]["y"]), BUTTON)
        self.assertFalse(p.db.phone(1)["guard"])

    @patch("live_phone.time.sleep")
    def test_after_refusal_continue_defending_without_a_second_tap(self, _):
        p = self.automatic()
        defence = view("8D JC", [["6D", None]], "take")
        frames = [view() for _ in range(8)] + [deepcopy(defence), deepcopy(defence)]
        p._capture = Mock(
            side_effect=[
                ({"frame": i, "game": g}, None, g) for i, g in enumerate(frames)
            ]
        )
        p.tick()
        p.memory.own.pending.sent -= 12
        p.last_move_at -= 15
        for _ in range(6):
            p.tick()
        calls = [c.args[1] for c in p.control.action.call_args_list]
        self.assertEqual(
            [(c["action"], c["frame"]) for c in calls],
            [("swipe", 1), ("tap", 4), ("swipe", 9)],
        )
        self.assertFalse(p.db.phone(1)["guard"])

    @patch("builtins.print")
    def test_trial_rejection_uses_next_button_and_continues(self, _):
        trial = object.__new__(once.SingleGame)
        trial.started = once.now()
        trial.nframes = trial.actions = 0
        trial.dealt = True
        trial.verify = Mock()
        trial.send = Mock()
        frames = (
            [view() for _ in range(7)]
            + [view("8D JC", [["6D", None]], "take") for _ in range(2)]
            + [{"phase": "profile"}]
        )
        trial.frame = Mock(
            side_effect=[
                ({"game": g, "frame": i}, g.get("action")) for i, g in enumerate(frames)
            ]
        )
        with (
            patch("farm_once.landmarks", side_effect=lambda a: (True, a, None)),
            patch.object(turn_history, "SETTLE_SECONDS", 0),
        ):
            trial.loop()
        self.assertEqual(
            [(c.args[0]["frame"], len(c.args[1])) for c in trial.send.call_args_list],
            [(1, 4), (4, 2), (8, 4)],
        )
