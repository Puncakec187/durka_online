"""Throw-in decisions from the phone's 36-card game. No network or account."""

from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import cards
import farm_once as once
import live_phone
import live_turns as turns
import table_view as tv


def attack(hand, piles, label="done"):
    cards_in_hand = hand.split()
    return {
        "phase": "table",
        "action": label,
        "uncertain": False,
        "trump": "C",
        "hand": cards_in_hand,
        "piles": piles,
        "centers": {c: [60 + i * 120, 1730] for i, c in enumerate(cards_in_hand)},
        "throw_target": [807, 960],
        "moves": cards.visible_moves(cards_in_hand, piles, "C", label),
        "button": [204, 2104],
        "report": label,
    }


class ThrowIn(TestCase):
    @patch("builtins.print")
    def test_no_blind_pass_and_no_delay_once_queen_is_clear(self, _print):
        complete = attack("AS 7H QH KH", [["8S", "QS"], ["QC", None]], "pass")
        complete.update(trump="H", stock_empty=False)
        unclear = {**complete, "piles": [["8S", "QS"], ["??", None]], "uncertain": True}
        trial = object.__new__(once.SingleGame)
        trial.started = once.now()
        trial.nframes = trial.actions = 0
        trial.dealt = True
        trial.verify = Mock()
        trial.send = Mock()
        states = [
            unclear,
            unclear,
            complete,
            unclear,
            complete,
            complete,
            complete,
            {"phase": "profile"},
        ]
        trial.frame = Mock(
            side_effect=[
                ({"game": dict(state), "frame": i}, None)
                for i, state in enumerate(states)
            ]
        )
        with patch("farm_once.landmarks", return_value=(True, "pass", None)):
            trial.loop()
        self.assertEqual(
            [(c.args[0]["frame"], c.args[1]) for c in trial.send.call_args_list],
            [(5, (204, 2104))],
        )
        port = object.__new__(live_phone.Port)
        port.last_move = None
        port.status = Mock()
        port.act = Mock()
        port.read = Mock(
            side_effect=[("not-clear", None, unclear), ("ok", None, complete)]
        )
        for g in (unclear, unclear, complete, complete, complete):
            port.play("initial", None, g, {"job": "farm", "started": 1})
        port.act.assert_called_once_with("ok", (204, 2104), "farm")

    def test_queen_of_clubs_turns_after_recovery(self):
        for g, expected in (
            (attack("AS 7H QH KH", [["8S", "QS"], ["QC", None]], "pass"), (204, 2104)),
            (attack("AC 6H 7H QH KH", [["6C", "QC"]]), (180, 1730, 807, 960)),
        ):
            g.update(trump="H", stock_empty=False)
            g["moves"] = cards.visible_moves(
                g["hand"], g["piles"], g["trump"], g["action"]
            )
            self.assertEqual(turns.turn(g), expected)
            self.assertEqual(turns.confirm_throw(g, expected, g), expected)
            unclear = {**g, "uncertain": True}
            self.assertIsNone(turns.turn(unclear))
            self.assertIsNone(turns.confirm_throw(g, expected, unclear))

    @patch("builtins.print")
    def test_defence_both_loops_use_new_coordinates_and_debounce_jitter(self, _print):
        first = attack("7S 9S", [["6S", None]], "take")
        first["targets"] = {"6S": [540, 890]}
        shifted = {
            **first,
            "centers": {"7S": [64, 1732], "9S": [180, 1730]},
            "targets": {"6S": [541, 884]},
        }
        move = (64, 1732, 541, 884)
        trial = object.__new__(once.SingleGame)
        trial.verify = Mock()
        trial.send = Mock()
        trial.started = once.now()
        trial.nframes = trial.actions = 0
        trial.dealt = True
        trial.frame = Mock(
            side_effect=[
                ({"game": g, "frame": n}, None)
                for n, g in enumerate(
                    (first, shifted, shifted, first, {"phase": "profile"})
                )
            ]
        )
        with patch("farm_once.landmarks", return_value=(True, "take", None)):
            trial.loop()
        trial.send.assert_called_once_with({"game": shifted, "frame": 1}, move, "play")
        port = object.__new__(live_phone.Port)
        port.last_move = None
        port.status = Mock()
        port.act = Mock()
        port.read = Mock(return_value=("second", None, shifted))
        p = {"job": "farm", "started": 1}
        port.play("initial", None, first, p)
        port.play("another", None, shifted, p)
        port.act.assert_called_once_with("second", move, "farm")

    def test_defence_rejects_moved_target_changed_suit_or_ambiguous_center(self):
        state = attack("7S 9S", [["6S", None]], "take")
        state["targets"] = {"6S": [540, 890]}
        action = turns.turn(state)
        self.assertEqual(action, (60, 1730, 540, 890))
        for changed in (
            {"targets": {"6S": [560, 890]}},
            {"trump": "H"},
            {"centers": {"7S": [60, 1730], "9S": [60, 1730]}},
            {"uncertain": True},
            {"action": "done"},
            {"hand": ["7H", "9S"]},
        ):
            self.assertIsNone(
                turns.confirm_defence(state, action, {**state, **changed})
            )

    def test_positions_from_last_game(self):
        examples = [
            ("JS 9D KD 8C KC", [["9S", "KS"]], "9D"),
            ("JS 9H KH KD 8C 9C KC", [["8S", "QS"]], "8C"),
            ("KH KD 8C 9C KC", [["JS", "TC"]], None),
            ("TH KD QC KC AC", [["6D", "TD"]], "TH"),
            ("8D QC KC AC", [["TH", "QH"]], "QC"),
            ("KC AC", [["8D", "AD"]], "AC"),
        ]
        for hand, piles, card in examples:
            with self.subTest(hand=hand):
                g = attack(hand, piles)
                expected = (*g["centers"][card], 807, 960) if card else (204, 2104)
                self.assertEqual(turns.turn(g), expected)
                with patch("farm_once.landmarks", return_value=(True, "done", None)):
                    self.assertEqual(once.move(g, None), expected)

    def test_matching_attack_and_cover_and_previous_piles(self):
        pairs = [["6D", "9D"], ["QH", "KH"]]
        for label in turns.THROW_ACTIONS:
            for rank in cards.RANKS:
                g = attack(rank + "S", pairs, label)
                expected = (60, 1730, 807, 960) if rank in "69QK" else (204, 2104)
                self.assertEqual(turns.turn(g), expected, (rank, label))

    def test_pass_can_add_and_prefers_non_trump(self):
        g = attack("6C KS 7S", [["6H", "KH"], ["7H", None]], "pass")
        # A stale empty list must not end the attack.
        g["moves"] = []
        self.assertEqual(turns.turn(g), (300, 1730, 807, 960))
        g = attack("6C KS", [["6H", "KH"]], "pass")
        self.assertEqual(turns.turn(g), (180, 1730, 807, 960))

    def test_limit_counts_attacks_only(self):
        piles = [[r + "S", r + "C"] for r in "6789TJ"]
        g = attack("6D", piles[:5])
        self.assertEqual(len(turns.turn(g)), 4)
        g = attack("6D", piles)
        g["moves"] = [{"kind": "add", "cards": ["6D"]}]
        self.assertEqual(turns.turn(g), (204, 2104))

    def test_never_pass_or_drag_on_partial_or_conflicting_read(self):
        for label in turns.THROW_ACTIONS:
            g = attack("9D KH", [["9S", "KS"]], label)
            with patch("farm_once.landmarks", return_value=(True, label, None)):
                for edit in [
                    {"uncertain": True},
                    {"piles": []},
                    {"piles": [["9S", "??"]]},
                    {"piles": [["9S", "7S"]]},
                    {"piles": [["9D", "JD"]]},
                    {"piles": [["9S", "KS"], ["9S", None]]},
                    {"centers": {}},
                    {"throw_target": None},
                    {"action": "wait"},
                    {"trump": "?"},
                    {"phase": "unknown"},
                    {"action": "ready"},
                ]:
                    self.assertIsNone(once.move({**g, **edit}, None), edit)
                self.assertIsNone(once.move(None, None))
                self.assertIsNone(once.move({"phase": "unknown"}, None))

    def test_avoid_cards_under_drop_point(self):
        felt = np.full((999, 486, 3), (150, 115, 77), np.uint8)
        felt[300:490, 185:320] = 250
        self.assertEqual(tv._throw_target(felt, 1, 1), [363, 432])
        felt[:] = 250
        self.assertIsNone(tv._throw_target(felt, 1, 1))

    def test_confirm_on_new_frame_only(self):
        g = attack("9D JS", [["9S", "KS"]])
        pt = turns.turn(g)
        for second in [
            attack("9D JS", [["9S", "TS"]]),
            attack("9D 7D", g["piles"]),
            {**g, "action": "pass"},
            {**g, "uncertain": True},
            {**g, "action": "ready"},
            {**g, "trump": "H"},
            {**g, "throw_target": [440, 960]},
        ]:
            self.assertIsNone(turns.confirm_throw(g, pt, second))
        shifted = {**g, "centers": {**g["centers"], "9D": [61, 1732]}}
        self.assertEqual(turns.confirm_throw(g, pt, shifted), (61, 1732, 807, 960))

    @patch("builtins.print")
    def test_trial_chain_without_duplicate_or_blind_pass(self, _print):
        game = object.__new__(once.SingleGame)
        game.started = once.now()
        game.nframes = game.actions = 0
        game.dealt = True
        game.verify = Mock()
        game.send = Mock()
        first = attack("9D KD 8C", [["9S", "KS"]])
        second = attack("KD 8C", [["9S", "KS"], ["9D", None]], "pass")
        final = attack("8C", second["piles"] + [["KD", None]], "pass")
        states = [
            first,
            first,
            {**first, "action": "wait"},
            first,
            second,
            second,
            final,
            final,
            {"phase": "profile"},
        ]
        game.frame = Mock(
            side_effect=[
                ({"game": s, "frame": n}, s.get("action")) for n, s in enumerate(states)
            ]
        )
        with patch(
            "farm_once.landmarks", side_effect=lambda label: (True, label, None)
        ):
            game.loop()
        self.assertEqual(
            [(c.args[0]["frame"], c.args[1]) for c in game.send.call_args_list],
            [(1, (60, 1730, 807, 960)), (5, (60, 1730, 807, 960)), (7, (204, 2104))],
        )

    def test_background_checks_frame_and_waits_for_change(self):
        phone = object.__new__(live_phone.Port)
        phone.last_move = None
        phone.status = Mock()
        phone.act = Mock()
        p = {"started": 123, "job": "farm"}
        first = attack("8C 6D", [["8S", "QS"]])
        second = attack("6D", [["8S", "QS"], ["8C", "TC"]])
        phone.read = Mock(
            side_effect=[("b", None, second), ("d", None, first), ("g", None, second)]
        )
        phone.play("a", None, first, p)
        phone.act.assert_not_called()
        phone.play("c", None, first, p)
        phone.play("e", None, first, p)
        phone.act.assert_called_once_with("d", (60, 1730, 807, 960), "farm")
        phone.play("f", None, second, p)
        self.assertEqual(phone.act.call_count, 2)
        phone.act.assert_called_with("g", (204, 2104), "farm")
