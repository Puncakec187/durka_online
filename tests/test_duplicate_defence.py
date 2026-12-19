"""Game 52. Reconstruct the recorded card names, detect physical targets on a synthetic table."""

from unittest import TestCase
from unittest.mock import patch

from PIL import Image
from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import canvas

import live_turns as turns
import strategy
import table_view as tv


def position(
    *,
    reverse=False,
    shift=0,
    attack="JS",
    cover="TS",
    hand=("QS", "KS"),
    trump="S",
    broken=False,
    joined=False,
    action="take",
):
    a = canvas()
    a[675:890, :] = (80, 114, 148)
    a[687:899, 61:251] = a[687:899, 257:451] = 255
    if joined:
        a[687:899, 140:350] = 255
    fan = [(77, 715, hand[0]), (280, 702, hand[1])]
    marks = []
    for i, x in enumerate((95, 257)):
        x += shift
        a[300:451, x : x + 91] = 255
        marks.append((x + 10, 308, attack))
        if i == int(reverse):
            a[316:467, x + 32 : x + 123] = 255
            marks.append((x + 42, 324, cover))
    if broken:
        a[480:631, 165:256] = 255
    with (
        patch.object(tv, "_button", return_value=action),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
        patch.object(tv, "_trump_and_stock", return_value=(trump, True)),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


def defended(*, rejected=False, card="TS", target="JC"):
    m = strategy.TableMemory()
    for _ in range(2):
        g = view(f"{card} QS KS", [[target, None]], "take", trump="S")
        g["stock_empty"] = True
        m.observe(g)
    m.played(g, (*g["centers"][card], *g["targets"][target]), rejected=rejected)
    return m


class DuplicateDefence(TestCase):
    def test_exact_logged_display_uses_only_uncovered_jack(self):
        for reverse in (True, False):
            m = strategy.TableMemory()
            first, fresh = position(reverse=reverse), position(reverse=reverse, shift=2)
            for g in (first, fresh):
                self.assertEqual(g["issue"], "duplicate")
                self.assertIsNone(turns.turn(g))
                m.observe(g)
                self.assertTrue(g["uncertain"])
                self.assertTrue(g["duplicate_defence"])
                self.assertNotIn("button", g)
                self.assertFalse(m.pairs or m.out or m.own.board.confirmed)
                self.assertNotIn("??", m.known)
            expected_x = round(((95 if reverse else 257) + 2 + 10 + 36) * 1080 / 486)
            point = (*fresh["centers"]["QS"], expected_x, round(368 * 2220 / 999))
            play(first, fresh).assert_called_once_with("new", point, "farm")

    def test_immediate_throw_after_drag_and_repeated_reads(self):
        for reverse in (True, False):
            m = defended()
            for _ in range(4):
                g = position(reverse=reverse)
                m.observe(g)
                self.assertIn(["JC", "TS"], g["piles"])
                self.assertIn(["JS", None], g["piles"])
                self.assertEqual(
                    turns.turn(g), (*g["centers"]["QS"], *g["targets"]["JS"])
                )
                self.assertNotIn("button", g)
            self.assertNotIn("JS", m.pairs)

    def test_confirmed_previous_pair_is_also_an_anchor(self):
        m = strategy.TableMemory()
        for _ in range(2):
            g = view("QS KS", [["8S", "TS"]], "wait", trump="S")
            g["stock_empty"] = True
            m.observe(g)
        g = position()
        m.observe(g)
        self.assertEqual(g["piles"], [["8S", "TS"], ["JS", None]])
        self.assertEqual(turns.turn(g)[:2], tuple(g["centers"]["QS"]))

    def test_partial_previous_hand_does_not_invent_the_old_attack(self):
        m = defended()
        m.own.pending.verified = False
        g = position()
        m.observe(g)
        self.assertEqual(g["piles"], [["??", "TS"], ["JS", None]])
        self.assertEqual(turns.turn(g), (*g["centers"]["QS"], *g["targets"]["JS"]))
        self.assertNotIn("button", g)

    def test_previous_cover_cannot_migrate_to_an_unrelated_hand(self):
        g = position(hand=("QS", "AS"))
        defended().observe(g)
        self.assertIsNone(turns.turn(g))

    def test_new_target_or_hand_cancels_the_drag(self):
        for fresh in (
            position(reverse=True),
            position(shift=12),
            position(hand=("QS", "AS")),
            position(action="wait"),
        ):
            m = strategy.TableMemory()
            first = position()
            m.observe(first)
            m.observe(fresh)
            self.assertIsNotNone(turns.turn(first))
            play(first, fresh).assert_not_called()

    def test_never_take_or_guess_from_bad_geometry_or_conflicting_history(self):
        for kw in (
            {"joined": True},
            {"broken": True},
            {"hand": ("?S", "KS")},
            {"hand": ("QS", "JS")},
            {"hand": ("6S", "8S")},
            {"attack": "9S"},
            {"cover": "??"},
            {"trump": "?"},
        ):
            g = position(**kw)
            strategy.TableMemory().observe(g)
            self.assertIsNone(turns.turn(g))
            self.assertNotIn("button", g)
        for m in (defended(rejected=True), defended(card="9S"), strategy.TableMemory()):
            g = position()
            if not m.own.pending:
                m.trump = "S"
                m.out.add("JS")
            m.observe(g)
            self.assertIsNone(turns.turn(g))

    def test_all_suits_and_different_ranks(self):
        for suit in "CDHS":
            g = position(
                attack="8" + suit,
                cover="7" + suit,
                hand=("9" + suit, "A" + suit),
                trump=suit,
            )
            strategy.TableMemory().observe(g)
            self.assertEqual(
                turns.turn(g), (*g["centers"]["9" + suit], *g["targets"]["8" + suit])
            )
