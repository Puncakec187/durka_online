"""Reproduce the lost simulateTouch reply in game 173 on local ports."""

from unittest import TestCase
from unittest.mock import Mock, patch

import test_twin_recovery as twin
from test_own_turns import queen, view

import live_turns
import phone_link
import services


def partial(shift=0):
    game = view("KC 6H 7H 8H JH", [["9D", "QD"], ["QC", None]], "take", trump="H")
    game.update(
        uncertain=True,
        issue="hand",
        cover_only=True,
        cover_cards=game["hand"],
        hand=["KC", "??", "6H", "7H", "8H", "JH"],
        centers={
            "KC": [67 + shift, 1756],
            "6H": [264, 1722],
            "7H": [456, 1702],
            "8H": [636, 1684],
            "JH": [818, 1669],
        },
        targets={"9D": [402, 829], "QD": [447, 862], "QC": [724, 833]},
    )
    game.pop("button")
    return game


class MissingReceipt(TestCase):
    def setUp(self):
        self.clock = self.enterContext(
            patch("phone_link.time.monotonic", return_value=100.0)
        )
        self.enterContext(patch("phone_link.time.sleep"))
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError))
        ports = twin.ParallelRecovery()
        ports.setUp()
        self.addCleanup(ports.doCleanups)
        self.db, self.a, self.b = ports.db, ports.a, ports.b
        self.a.control.action.side_effect = [services.TemporaryError("PRIVATE"), None]

        def capture():
            index = self.a._capture.call_count
            g = partial(index)
            self.a.last = self.clock.return_value
            return {"frame": index, "game": g}, None, g

        self.a._capture = Mock(side_effect=capture)

    def test_partial_defence_after_lost_reply_uses_current_coordinates_once(self):
        a = self.a
        a.tick()
        self.assertTrue(a.link.interrupted)
        self.b.tick()
        self.assertFalse(self.b.link.interrupted)
        self.b.control.action.assert_called_once()
        for stamp in (101, 103):
            self.clock.return_value = stamp
            a.tick()
            a.control.action.assert_called_once()
        self.clock.return_value = 105
        a.tick()
        self.assertFalse(a.link.interrupted)
        self.assertEqual(
            [
                (c.args[1]["frame"], c.args[1]["x"], c.args[1]["endX"])
                for c in a.control.action.call_args_list
            ],
            [(2, 69, 724), (6, 73, 724)],
        )
        self.assertEqual(a.control.task.call_count, 1)
        self.clock.return_value = 116
        for _ in range(3):
            a.tick()
        self.assertEqual(a.control.action.call_count, 2)
        notes = str(self.db.sql("SELECT note FROM logs"))
        self.assertIn("KC", notes)
        self.assertNotIn("PRIVATE", notes)

    def test_second_lost_receipt_does_not_authorize_another_drag(self):
        a = self.a
        a.control.action.side_effect = TimeoutError()
        for stamp in (100, 104, 105, 110, 115, 120):
            self.clock.return_value = stamp
            a.tick()
        self.assertEqual(a.control.action.call_count, 2)
        self.assertIsNone(a.link.unconfirmed)

    def test_late_cover_on_confirmation_frame_cancels_the_drag(self):
        a = self.a
        a.tick()
        self.clock.return_value = 105
        a.tick()
        after = view("6H 7H 8H JH", [["9D", "QD"], ["QC", "KC"]], "wait", trump="H")
        a._capture.side_effect = [
            ({"frame": i, "game": g}, None, g)
            for i, g in [(4, partial()), (5, after), (6, after)]
        ]
        a.tick()
        a.tick()
        a.control.action.assert_called_once()

    def test_pending_task_has_priority_over_screen_rechecks(self):
        a = self.a

        def uncertain(s, data):
            s["task"] = ({53}, 100)
            raise TimeoutError

        a.control.action.side_effect = uncertain
        a.control.task.return_value = {"pending": True, "stage": "queued"}
        a.tick()
        self.assertIsNone(a.link.unconfirmed)
        self.clock.return_value = 109
        for _ in range(3):
            a.tick()
        self.assertEqual(a._capture.call_count, 2)
        a.control.action.assert_called_once()

    def test_receipts_must_be_distinct_in_one_epoch(self):
        link = self.a.link
        self.a.tick()
        self.clock.return_value = 105
        self.assertFalse(link.can_play(partial(), receipt=2))
        self.assertFalse(link.can_play(partial(), receipt=3))
        self.assertFalse(link.can_play(partial(), receipt=3))
        link.lost()
        self.assertFalse(link.can_play(partial(), receipt=4))
        self.assertTrue(link.can_play(partial(), receipt=5))
        for receipt, point in [
            (4, (67, 1756, 724, 833)),
            (5, (67, 1756, 724, 833)),
            (6, (264, 1722, 724, 833)),
            (6, (204, 2104)),
        ]:
            self.assertFalse(link.confirm(partial(), receipt=receipt, point=point))
        self.assertTrue(link.interrupted)

    def test_different_hand_or_inferred_source_cannot_unlock_same_table(self):
        self.a.tick()
        self.clock.return_value = 105
        link = self.a.link
        for key, value in [
            ("hand", ["KC", "AC", "6H", "7H", "8H", "JH"]),
            ("hand", ["??", "KC", "6H", "7H", "8H", "JH"]),
            ("stock_empty", True),
            ("cover_cards", ["6H"]),
            ("restored_sources", ["KC"]),
            ("own_card", "KC"),
            ("replan", 1),
        ]:
            for receipt in (3, 4, 5):
                self.assertFalse(
                    link.can_play({**partial(), key: value}, receipt=receipt)
                )
        self.assertFalse(link.can_play(partial(), receipt=6))

    def test_full_lead_and_throw_require_a_new_matching_card_decision(self):
        for game in (view("7C 8H 9D JS", [], "lead"), queen()):
            link = phone_link.Link(lambda: True, Mock())
            point = live_turns.turn(game)
            self.assertEqual(len(point), 4)
            link.remember(game)
            link.lost()
            link.missing_receipt(game, point, 1)
            self.clock.return_value += 6
            self.assertFalse(link.can_play(game, receipt=2))
            self.assertTrue(link.can_play(game, receipt=3))
            self.assertTrue(link.confirm(dict(game), receipt=4, point=point))

    def test_never_retry_a_tap_or_an_inferred_drag(self):
        for state, point in [
            (partial(), (204, 2104)),
            (dict(partial(), restored_card="KC"), (67, 1756, 724, 833)),
            (partial(), (67, 1756, 402, 829)),
        ]:
            link = phone_link.Link(lambda: True, Mock())
            link.remember(state)
            link.lost()
            link.missing_receipt(state, point, 1)
            self.clock.return_value += 7
            self.assertIsNone(link.unconfirmed)
            for n in range(2, 6):
                self.assertFalse(link.can_play(partial(), receipt=n))
