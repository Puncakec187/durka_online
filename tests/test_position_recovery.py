"""General position checks based on recorded games, without network I/O."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image
from test_parallel_replay import play
from test_recovery_turns import canvas, screen

import cards
import live_phone as lp
import live_turns as turns
import strategy
import table_view as tv

HAND = ["KS", "9D", "TD", "JH", "AH"]
DEFENDING = ["JS", "KS", "9D", "TD", "AH"]
CLUBS = ["6C", "8C", "9C", "QC", "KC"]


def lead(remaining, card, trump, reads):
    m = strategy.TableMemory()
    for _ in range(2):
        before = screen([card, *remaining], [], "lead", trump=trump, space=72)
        m.observe(before)
    m.played(before, (*before["centers"][card], 540, 960))
    for _ in range(reads):
        m.observe(screen(remaining, [[card, None]], "wait", trump=trump, space=85))
    return m


def rescan(raw, first, *, second=None, attacks=None, expected=None, discarded=()):
    if second is None:
        second = deepcopy(first)
    with patch.object(tv, "read_table", side_effect=[first, second]):
        return tv.recover_frame(
            object(),
            raw,
            trump=raw["trump"],
            attacks=attacks,
            expected=expected,
            discarded=discarded,
        )


class PartialHands(TestCase):
    def defence(self, xs, card, *, retry=True):
        labels = ["JS", "QS", "9H", "JH", "6D", card, "JD", "QD", "6C", "JC"]
        fan = list(zip(xs, [738, 731, 722, 718, 711, 708, 704, 700, 697, 695], labels))
        board = [(143, 317, "KD"), (170, 328, "QC"), (284, 317, "KC")]
        piles = [["KD", "QC"], ["KC", None]]
        image = Image.fromarray(canvas()).resize((1080, 2220))
        with (
            patch.object(tv, "_button", return_value="take"),
            patch.object(tv, "_trump_and_stock", return_value=("C", True)),
            patch.object(tv, "_read_hand", return_value=fan),
            patch.object(tv, "_read_board", return_value=(board, piles, True)),
            patch.object(tv, "_visible_sources", return_value=["JC"]),
        ):
            return tv.read_table(
                image, interpolation=tv.cv.INTER_LINEAR if retry else None
            )

    def test_game_78_two_complete_reads_prove_no_cover_for_trump_king(self):
        raw = self.defence(
            [16, 60, 102, 143, 188, 220, 268, 304, 352, 391], "?D", retry=False
        )
        first = self.defence([16, 60, 102, 143, 187, 220, 268, 304, 352, 391], "TD")
        second = self.defence([16, 60, 102, 144, 186, 220, 269, 305, 353, 391], "TD")
        self.assertIsNone(turns.turn(raw))
        self.assertNotIn("button", raw)
        fixed = rescan(raw, first, second=second)
        self.assertEqual(fixed["hand"][5], "TD")
        self.assertFalse(fixed["uncertain"])
        play(fixed, deepcopy(fixed)).assert_called_once_with(
            "new", tuple(fixed["button"]), "farm"
        )
        conflict = self.defence([16, 60, 102, 144, 186, 220, 269, 305, 366, 391], "TD")
        for bad in (
            raw,
            conflict,
            {**second, "trump": "H"},
            {**second, "hand": second["hand"][:-1]},
        ):
            self.assertIs(rescan(raw, first, second=bad), raw)
        self.assertIs(rescan(raw, first, second=second, discarded={"TD"}), raw)
        self.assertIsNone(turns.confirm_defence(fixed, turns.turn(fixed), raw))

    def lead_frame(self, x=401, card="AD", *, extra=False):
        fan = [(9, 739, "?S"), (54, 731, "JS"), (92, 724, "TS")]
        if extra:
            fan.append((141, 718, "?C"))
        with patch.object(tv, "_visible_sources", return_value=[card]):
            return screen(
                piles=[], action="lead", trump="H", fan=[*fan, (x, 694, card)]
            )

    def test_game_79_lead_from_isolated_corner_only_on_fresh_confirmation(self):
        raw = self.lead_frame()
        self.assertIsNone(turns.turn(raw))
        frames = []
        for x in (401, 403):
            frame = rescan(self.lead_frame(x), self.lead_frame(x, extra=True))
            self.assertTrue(frame["uncertain"])
            self.assertNotIn("button", frame)
            self.assertEqual(frame["lead_cards"], ["AD"])
            frames.append(frame)
        first, fresh = frames
        with patch.object(tv, "first_visible_card", side_effect=AssertionError):
            play(first, fresh).assert_called_once_with(
                "new", (*fresh["centers"]["AD"], 540, 960), "farm"
            )
        for changed in (
            raw,
            {**fresh, "action": "wait"},
            {**fresh, "trump": "S"},
            {**fresh, "piles": [["9D", None]]},
            rescan(self.lead_frame(380), self.lead_frame(380)),
            rescan(self.lead_frame(card="KD"), self.lead_frame(card="KD")),
        ):
            self.assertIsNone(turns.confirm_lead(first, turns.turn(first), changed))

    def test_partial_lead_requires_three_matching_visible_corners(self):
        raw = self.lead_frame()
        for changed in (
            self.lead_frame(365),
            self.lead_frame(card="KD"),
            {**raw, "lead_check": {}},
            {**raw, "piles": [["8D", None]]},
        ):
            self.assertIs(rescan(raw, raw, second=changed), raw)
        self.assertIs(rescan(raw, raw, discarded={"AD"}), raw)


class Duplicates(TestCase):
    def test_self_cover_fix_from_previously_seen_attack(self):
        m = lead(HAND, "8D", "H", 1)
        states = []
        for shift in (0, 2):
            raw = screen(HAND, [["8D", "8D"]], "done", trump="H", space=85)
            read = screen(
                HAND, [["8D", "JD"]], "done", trump="H", space=85, shift=shift
            )
            self.assertIsNone(turns.turn(raw))
            g = rescan(
                raw, read, attacks=m.own.visible_attacks(raw), expected=m.hand.confirmed
            )
            m.observe(g)
            self.assertEqual(g["piles"], [["8D", "JD"]])
            self.assertTrue(g["rescanned"])
            states.append(g)
        self.assertIn("8D", m.own.confirmed)
        self.assertEqual(
            turns.confirm_throw(states[0], turns.turn(states[0]), states[1]),
            tuple(states[1]["button"]),
        )
        play(*states).assert_called_once_with("new", tuple(states[1]["button"]), "farm")

    def test_repeated_hand_card_is_not_an_attack(self):
        states = []
        for shift in (0, 2):
            raw = screen(
                DEFENDING, [["TC", "JH"], ["JS", None]], "take", trump="H", space=85
            )
            read = screen(
                DEFENDING,
                [["TC", "JH"], ["JC", None]],
                "take",
                trump="H",
                space=85,
                shift=shift,
            )
            g = rescan(raw, read, expected=set(DEFENDING))
            self.assertTrue(g["rescanned"])
            self.assertNotIn("JS", g["targets"])
            states.append(g)
        point = (*states[1]["centers"]["AH"], *states[1]["targets"]["JC"])
        play(*states).assert_called_once_with("new", point, "farm")

    def test_same_rule_for_all_ranks_and_suits(self):
        for rank in cards.RANKS:
            for a, b in (("H", "D"), ("D", "H"), ("C", "S"), ("S", "C")):
                held = rank + a
                hand = [held]
                raw = {
                    "action": "take",
                    "issue": "duplicate",
                    "hand": hand,
                    "piles": [[held, None]],
                }
                corrected = {**raw, "piles": [[rank + b, None]]}
                self.assertTrue(tv._duplicate_read(raw, corrected, set(hand), {}))
                self.assertFalse(tv._duplicate_read(raw, corrected, set(), {}))
                self.assertFalse(
                    tv._duplicate_read(
                        raw, {**corrected, "piles": [[None, None]]}, set(hand), {}
                    )
                )

    def test_cannot_rewrite_an_unanchored_or_conflicting_cover(self):
        raw = screen(HAND, [["8D", "8D"]], "done", trump="H", space=85)
        read = screen(HAND, [["8D", "JD"]], "done", trump="H", space=85)
        other = screen(HAND, [["8D", "KD"]], "done", trump="H", space=85)
        for override in (
            {"attacks": {}},
            {"attacks": {"8D": "KD"}},
            {"expected": None},
            {"second": other},
            {"discarded": {"JD"}},
        ):
            args = {"expected": set(HAND), "attacks": {"8D": None}, **override}
            self.assertIs(rescan(raw, read, **args), raw)
        no_anchor = lead(HAND, "8D", "H", 0)
        self.assertFalse(no_anchor.own.visible_attacks(raw))


class PartialAttacks(TestCase):
    def test_partial_rescan_without_history_must_match_visible_ink(self):
        raw = screen(CLUBS, [["7?", "AH"]], "done", trump="C", space=85)
        read = screen(CLUBS, [["7H", "AH"]], "done", trump="C", space=85)
        raw["attack_check"]["ink"] = "CS"
        self.assertIs(rescan(raw, read), raw)
        raw["attack_check"]["ink"] = "DH"
        self.assertIs(rescan(raw, read, attacks={"7D": None}), raw)
        self.assertTrue(rescan(raw, read)["rescanned"])

    def test_unread_rank_or_suit_confirmed_by_our_history(self):
        for actual, hidden, cover, trump in (
            ("7H", "?H", "AH", "C"),
            ("TS", "T?", "KS", "H"),
            ("8D", "?D", "JD", "H"),
        ):
            m = lead(CLUBS, actual, trump, 2)
            frames = []
            for _ in range(2):
                g = screen(CLUBS, [[hidden, cover]], "done", trump=trump, space=85)
                self.assertIsNone(turns.turn(g))
                m.observe(g)
                self.assertEqual(g["piles"], [[actual, cover]])
                self.assertEqual(g["own_card"], actual)
                frames.append(g)
            self.assertIsNotNone(
                turns.confirm_throw(frames[0], turns.turn(frames[0]), frames[1])
            )
            if actual == "7H":
                self.assertEqual(turns.turn(frames[0]), tuple(frames[0]["button"]))

    def test_partial_needs_compatible_ink_and_same_game(self):
        for mode in (
            "one",
            "color",
            "discarded",
            "epoch",
            "suit",
            "rank",
            "unknown",
            "bad_cover",
        ):
            with self.subTest(mode=mode):
                m = lead(CLUBS, "7H", "C", 1 if mode == "one" else 2)
                if mode == "discarded":
                    m.out.add("7H")
                corner = {
                    "color": "7?",
                    "suit": "?D",
                    "rank": "8?",
                    "unknown": "??",
                }.get(mode, "?H")
                g = screen(
                    CLUBS,
                    [[corner, "6H" if mode == "bad_cover" else "AH"]],
                    "done",
                    trump="C",
                    space=85,
                )
                if mode == "color":
                    g["attack_check"]["ink"] = "CS"
                m.observe(g, epoch=int(mode == "epoch"))
                self.assertIsNone(turns.turn(g))


def adjacent(*, hand=DEFENDING, attack="JC", broken=False):
    a = canvas()
    a[300:451, 54:145] = 255
    a[316:467, 86:177] = 255
    a[300:451, 199:290] = 255
    a[300:456, 345:450] = 255
    if broken:
        a[490:626, 190:271] = 255
    fan = [(16 + i * 85, 721, c) for i, c in enumerate(hand)]
    marks = [(64, 316, "TC"), (95, 327, "JH"), (209, 316, attack), (357, 316, "TS")]
    with (
        patch.object(tv, "_button", return_value="take"),
        patch.object(tv, "_trump_and_stock", return_value=("H", False)),
        patch.object(tv, "_read_hand", return_value=fan),
        patch.object(tv, "_scan", return_value=marks),
    ):
        return tv.read_table(Image.fromarray(a).resize((1080, 2220)))


class SeparateTargets(TestCase):
    def test_legal_drag_on_the_other_clear_target(self):
        g, fresh = adjacent(), adjacent()
        self.assertTrue(g["uncertain"])
        self.assertTrue(g["isolated_defence"])
        self.assertNotIn("button", g)
        self.assertEqual(g["piles"], [["TC", "JH"], ["JC", None], ["TS", "??"]])
        point = (*fresh["centers"]["AH"], *fresh["targets"]["JC"])
        self.assertEqual(turns.turn(g), point)
        play(g, fresh).assert_called_once_with("new", point, "farm")

    def test_never_take_or_guess_unclear_target(self):
        for g in (
            adjacent(broken=True),
            adjacent(attack="JS"),
            adjacent(attack="?C"),
            adjacent(hand=[*DEFENDING[:-1], "QS"]),
            adjacent(hand=[*DEFENDING[:-1], "?H"]),
        ):
            self.assertIsNone(turns.turn(g))
            self.assertNotIn("button", g)
        g = adjacent()
        changed = adjacent(attack="QC")
        self.assertIsNone(turns.confirm_defence(g, turns.turn(g), changed))


class OpeningAnimation(TestCase):
    def test_clear_frame_supersedes_edge_and_requires_fresh_confirmation(self):
        cards = ["AS", "6H", "TH", "QH", "7D", "9C"]
        partial = screen(cards, [], "lead", trump="?", space=72)
        first = screen(cards, [], "lead", trump="C", space=72)
        for change in (False, True):
            phone = object.__new__(lp.Port)
            phone.last_move = None
            phone.act = Mock()
            phone.status = Mock()
            last = screen(cards, [], "wait" if change else "lead", trump="C", space=72)
            phone.read = Mock(
                side_effect=[("first", None, first), ("last", None, last)]
            )
            with patch.object(tv, "first_visible_card", return_value=(64, 1750)):
                phone.play("old", None, partial, {"job": "farm", "started": 1})
            self.assertEqual(phone.read.call_count, 2)
            if change:
                phone.act.assert_not_called()
            else:
                phone.act.assert_called_once_with(
                    "last", (*last["centers"]["6H"], 540, 960), "farm"
                )
