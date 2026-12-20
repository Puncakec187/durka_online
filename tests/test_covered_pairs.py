"""Defend after covered attack indices disappear. No devices or network."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_own_turns import view
from test_recovery_turns import canvas, screen

import cards
import live_turns as turns
import strategy
import table_view as tv

HAND = ["QS", "7H", "JD", "KC"]


def after_cover(shift=0):
    a = canvas()
    a[300:470, 95:208] = 255
    a[300:453, 257:353] = 255
    marks = [(121, 325, "TD"), (266, 312, "8S")]
    fan = [(14 + 100 * i + shift, 721, card) for i, card in enumerate(HAND)]
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(tv, "_trump_and_stock", return_value=("C", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


def hidden(hand, piles, trump):
    """Provide fresh geometry only for the visible indices of the table."""
    state = view(hand, piles, "take", trump=trump)
    points = {k: state.pop(k) for k in ("targets", "centers", "button", "throw_target")}
    points["targets"].pop("??", None)
    points.update(transfer=False, ink={})
    state.update(uncertain=True, issue="board", board_check=points, moves=[])
    return state


class CoveredPairs(TestCase):
    def prepare(self, rejected=False):
        memory = strategy.TableMemory()
        for _ in range(2):
            before = screen(["QS", "7H", "TD", "JD", "KC"], [["8D", None]], "take")
            memory.observe(before)
        drag = (*before["centers"]["TD"], *before["targets"]["8D"])
        self.assertEqual(turns.turn(before), drag)
        memory.played(before, drag, rejected=rejected)
        return memory

    def test_drag_queen_onto_new_eight_on_both_reads(self):
        memory = self.prepare()
        first, fresh = after_cover(), after_cover(2)
        for state in (first, fresh):
            self.assertEqual(state["piles"], [["??", "TD"], ["8S", None]])
            self.assertIsNone(turns.turn(state))
            memory.observe(state)
            self.assertIsNotNone(turns.turn(state))
            drag = (*state["centers"]["QS"], *state["targets"]["8S"])
            self.assertEqual(turns.turn(state), drag)
        self.assertEqual(turns.confirm_defence(first, turns.turn(first), fresh), drag)

    def test_rejected_or_stale_cover_cannot_authorize_a_move(self):
        for rejected, epoch in ((True, 0), (False, 1)):
            with self.subTest(rejected=rejected, epoch=epoch):
                memory = self.prepare(rejected)
                for _ in range(2):
                    state = after_cover()
                    memory.observe(state, epoch=epoch)
                    self.assertIsNone(turns.turn(state))

    def test_every_legal_pair_on_the_36_card_deck(self):
        deck = sorted(strategy.PACK)
        count = 0
        for trump in cards.SUITS:
            for attack in deck:
                for cover in deck:
                    if not cards.beats(cover, attack, trump):
                        continue
                    target = next(
                        c
                        for c in deck
                        if c[0] == attack[0]
                        and c not in (attack, cover)
                        and c[1] != trump
                    )
                    reply = next(
                        c
                        for c in deck
                        if c not in (attack, cover, target)
                        and cards.beats(c, target, trump)
                    )
                    m = strategy.TableMemory()
                    for _ in range(2):
                        first = view(
                            cover + " " + reply, [[attack, None]], "take", trump=trump
                        )
                        m.observe(first)
                    m.played(
                        first, (*first["centers"][cover], *first["targets"][attack])
                    )
                    frames = [
                        hidden(reply, [[target, None], ["??", cover]], trump)
                        for _ in range(2)
                    ]
                    for g in frames:
                        m.observe(g)
                        self.assertEqual(g["piles"][1], [attack, cover])
                        self.assertEqual(set(g["targets"]), {target})
                    point = (*g["centers"][reply], *g["targets"][target])
                    self.assertEqual(
                        turns.confirm_defence(
                            frames[0], turns.turn(frames[0]), frames[1]
                        ),
                        point,
                    )
                    self.assertEqual(m.own.covers, {attack: cover})
                    count += 1
        self.assertEqual(count, 1548)

    def test_reordered_pairs_keep_their_own_cover_across_followup_drags(self):
        m = self.prepare()
        for _ in range(2):
            board = after_cover()
            m.observe(board)
        m.played(board, turns.turn(board))
        for _ in range(2):
            second = hidden("7H JD KC", [["??", "QS"], ["8H", None], ["??", "TD"]], "C")
            m.observe(second)
            self.assertEqual(
                second["piles"], [["8S", "QS"], ["8H", None], ["8D", "TD"]]
            )
        self.assertEqual(m.own.covers, {"8D": "TD", "8S": "QS"})
        for pair in (["8S", "??"], ["??", "QS"]):
            more = hidden("7H JD KC", [["??", "TD"], pair, ["8H", None]], "C")
            m.observe(more)
            self.assertEqual(more["piles"], [["8D", "TD"], ["8S", "QS"], ["8H", None]])
            self.assertEqual(
                turns.turn(more), (*more["centers"]["KC"], *more["targets"]["8H"])
            )

    def test_conflicts_cannot_authorize_old_moves(self):
        for mode in (
            "discard",
            "mismatch",
            "new_hand",
            "empty",
            "wrong_rank",
            "stock",
            "missing",
        ):
            m = self.prepare()
            g = after_cover()
            if mode == "discard":
                m.out.add("8D")
            elif mode == "mismatch":
                g["piles"][0][1] = "QD"
            elif mode == "new_hand":
                g = hidden("QS 7H JD KC 9C", g["piles"], "C")
            elif mode == "empty":
                m.observe(view("QS 7H JD KC", [], "wait"))
            elif mode == "wrong_rank":
                g = hidden("QS 7H JD KC", [["??", "TD"], ["9S", None]], "C")
            elif mode == "stock":
                g["stock_empty"] = True
            else:
                g["board_check"]["targets"].clear()
            m.observe(g)
            self.assertIsNone(turns.turn(g), mode)
