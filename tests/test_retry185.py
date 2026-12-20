"""Unchanged multi-attack defence, including a lost preview in game 204."""

import time
from itertools import permutations
from unittest import TestCase
from unittest.mock import Mock, patch

import cards
import live
import live_phone
import live_turns as turns
import phone_link
import strategy


def frame(shift=0, suits=cards.SUITS):
    tr = str.maketrans(cards.SUITS, "".join(suits))
    hand = "AS 7H TD KC".translate(tr).split()
    piles = [
        [a.translate(tr), b and b.translate(tr)]
        for a, b in (
            ("8S", "9S"),
            ("8D", None),
            ("9H", "QC"),
            ("9D", None),
            ("QS", None),
        )
    ]
    return {
        "phase": "table",
        "action": "take",
        "uncertain": False,
        "hand": hand,
        "piles": piles,
        "trump": suits[0],
        "stock_empty": False,
        "report": "Защита",
        "moves": cards.visible_moves(hand, piles, suits[0], "take"),
        "centers": {
            c: [x + shift, y]
            for c, (x, y) in zip(
                hand, [(67, 1756), (311, 1720), (529, 1691), (780, 1673)]
            )
        },
        "targets": {
            a: [x + shift, y]
            for (a, _), (x, y) in zip(
                piles, [(222, 604), (560, 602), (873, 604), (402, 1064), (727, 1053)]
            )
        },
        "button": [204, 2104],
    }


class RetryDefence(TestCase):
    def test_one_reply_can_move_to_another_target_of_any_lower_rank(self):
        for suit in cards.SUITS:
            for i, rank in enumerate(cards.RANKS[2:], 2):
                with self.subTest(suit=suit, rank=rank):
                    card = rank + suit
                    low, high = [c + suit for c in cards.RANKS[i - 2 : i]]
                    game = dict(
                        frame(),
                        hand=[card],
                        piles=[[low, None], [high, None]],
                        centers={card: [200, 1700]},
                        targets={low: [300, 900], high: [700, 900]},
                    )
                    game["moves"] = cards.visible_moves(
                        game["hand"], game["piles"], game["trump"], "take"
                    )
                    memory = strategy.TableMemory()
                    memory.observe(game)
                    initial = turns.turn(game)
                    memory.played(game, initial)
                    memory.own.pending.sent -= 6
                    memory.observe(dict(game))
                    later = dict(game)
                    memory.observe(later)
                    self.assertEqual(initial, (200, 1700, 700, 900))
                    self.assertEqual(turns.turn(later), (200, 1700, 300, 900))

    def test_change_target_without_spending_an_extra_trump(self):
        for suits in permutations(cards.SUITS):
            with self.subTest(suits=suits):
                memory = strategy.TableMemory()
                game = frame(suits=suits)
                memory.observe(game)
                for i, move in enumerate(
                    (
                        (67, 1756, 727, 1053),
                        (529, 1691, 402, 1064),
                        (780, 1673, 560, 602),
                    )
                ):
                    self.assertEqual(turns.turn(game), move)
                    memory.played(game, move, rejected=i == 1)
                    memory.own.pending.sent -= 6
                    memory.observe(frame(suits=suits))
                    self.assertTrue(memory.own.waiting)
                    game = frame(suits=suits)
                    memory.observe(game)
                self.assertTrue(memory.own.waiting)
                self.assertNotIn("replan", game)

    def test_no_retry_after_ambiguous_dispatch_tap_or_changed_frame(self):
        for point in (turns.turn(frame()), (204, 2104)):
            link = phone_link.Link(lambda: True, Mock())
            link.remember(frame(), point)
            link.lost()
            self.assertFalse(link.can_play(frame()))
            link.completed()
            self.assertFalse(link.can_play(frame()))
            link.completed_at -= 6
            self.assertFalse(link.can_play(dict(frame(), uncertain=True)))
            self.assertFalse(link.can_play(dict(frame(), restored_sources=["AS"])))
            if len(point) == 2:
                self.assertFalse(link.can_play(frame()))
                continue
            first = frame()
            self.assertTrue(link.can_play(first))
            self.assertFalse(link.confirm(frame(), point=point))
            self.assertFalse(link.confirm(frame(), point=(204, 2104)))
            self.assertFalse(
                link.confirm(dict(frame(), stock_empty=True), point=turns.turn(first))
            )

    @patch("live_phone.time.sleep")
    def test_live_loop_rechecks_both_frames_after_loss_and_stops_at_target_limit(
        self, _
    ):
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

        def capture(n):
            g = frame(n)
            return {"frame": n, "game": g}, None, g

        port._capture = Mock(side_effect=[capture(n) for n in range(1, 11)])
        port.tick()
        port.memory.own.pending.sent -= 6
        port.tick()
        port.tick()
        self.assertEqual(port.control.action.call_count, 2)
        port.link.lost()
        port.tick()
        self.assertEqual(port.control.action.call_count, 2)
        port.link.completed_at -= 6
        port.tick()
        self.assertFalse(port.link.interrupted)
        port.link.lost()
        port.link.completed_at -= 6
        port.tick()
        port.tick()
        moves = [c.args[1] for c in port.control.action.call_args_list]
        self.assertEqual(
            [(m["frame"], m["x"], m["endX"]) for m in moves],
            [(2, 69, 729), (5, 534, 407), (8, 788, 568)],
        )
