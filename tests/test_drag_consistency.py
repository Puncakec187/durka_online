"""Games 50 and 77. Recorded fan corners, synthetic felt, no device access."""

from copy import deepcopy
from unittest import TestCase

from test_own_turns import view
from test_parallel_replay import play
from test_recovery_turns import screen

import live_turns as turns
import strategy


class CoveredThrow(TestCase):
    def sent_throw(self, *, count=2, rejected=False):
        memory = strategy.TableMemory()
        for _ in range(count):
            before = view("6S 8S KC TD JD", [["JC", "AC"]], trump="H")
            memory.observe(before)
        point = turns.turn(before)
        self.assertEqual(point[:2], tuple(before["centers"]["JD"]))
        memory.played(before, point, rejected=rejected)
        return memory

    def covered(self, action="done", shift=0):
        fan = [(18, 738, "6S"), (126, 721, "8S"), (231, 708, "KC"), (333, 699, "TD")]
        return screen(
            ["6S", "8S", "KC", "TD"],
            [["JC", "AC"], ["J?", "KD"]],
            action,
            trump="H",
            fan=[(x + shift, y, card) for x, y, card in fan],
        )

    def test_game_77_cover_before_first_clear_frame(self):
        memory = self.sent_throw()
        wait = self.covered("wait")
        memory.observe(wait)
        self.assertIsNone(turns.turn(wait))
        first, fresh = self.covered(), self.covered(shift=3)
        self.assertIsNone(turns.turn(first))
        memory.observe(first)
        self.assertNotIn("JD", memory.own.confirmed)
        memory.observe(fresh)
        self.assertIn("JD", memory.own.confirmed)
        later = self.covered()
        memory.observe(later)
        for frame in (first, fresh, later):
            self.assertEqual(frame["piles"], [["JC", "AC"], ["JD", "KD"]])
            self.assertEqual(frame["own_card"], "JD")
        play(first, fresh).assert_called_once_with(
            "new", (*fresh["centers"]["KC"], *fresh["throw_target"]), "farm"
        )

    def test_another_rank_suit_and_insertion_point(self):
        memory = strategy.TableMemory()
        for _ in range(2):
            before = view("6C 7C 8S TD QS", [["8D", "AD"]], trump="H")
            memory.observe(before)
        memory.played(before, turns.turn(before))
        frame = screen(
            ["6C", "7C", "TD", "QS"], [["8?", "JS"], ["8D", "AD"]], trump="H"
        )
        frame["attack_check"]["ink"] = "CS"
        memory.observe(frame)
        self.assertEqual(frame["piles"][0], ["8S", "JS"])

    def test_insufficient_or_conflicting_evidence_blocks_throw(self):
        template = self.covered()
        for options in ({"count": 1}, {"rejected": True}):
            with self.subTest(options=options):
                memory = self.sent_throw(**options)
                frame = deepcopy(template)
                memory.observe(frame)
                self.assertIsNone(turns.turn(frame))
        for change in (
            {"stock_empty": True},
            {"attack_check": {**template["attack_check"], "ink": "CS"}},
            {"hand": ["6S", "8S", "KC", "TD", "JD"]},
            {"piles": [["JC", "QC"], ["J?", "KD"]]},
            {"piles": [["JC", "AC"], ["Q?", "KD"]]},
            {"piles": [["JC", "AC"], ["J?", "9D"]]},
            {"piles": [["JC", "AC"], ["J?", "KH"], ["KD", "AD"]]},
        ):
            with self.subTest(change=change):
                memory = self.sent_throw()
                frame = {**deepcopy(template), **change}
                memory.observe(frame)
                self.assertNotIn("own_card", frame)
                self.assertIsNone(turns.turn(frame))


CASES = (
    (
        "8C KC AC 8H JH AD",
        "8C",
        "QC",
        "8H",
        [(16, 737), (70, 752), (102, 723), (190, 713), (271, 705), (362, 698)],
    ),
    (
        "KC AC JH 6D AD 9S",
        "AC",
        None,
        "AD",
        [(16, 737), (70, 752), (102, 723), (190, 713), (275, 705), (356, 698)],
    ),
    (
        "TC KC JH 6D AD 9S",
        "6D",
        "QD",
        None,
        [(8, 739), (102, 723), (154, 743), (189, 713), (275, 705), (356, 698)],
    ),
    (
        "TC KC JH QH 9S TS",
        "TC",
        "AC",
        None,
        [(16, 737), (70, 752), (102, 723), (184, 713), (274, 705), (353, 698)],
    ),
)


def sent(hand, card, *, rejected=False, count=2):
    m = strategy.TableMemory()
    for _ in range(count):
        before = view(hand, [], "lead", trump="S")
        m.observe(before)
    m.played(before, (*before["centers"][card], 540, 960), rejected=rejected)
    return m


def fan(case=CASES[0], *, shift=0, level=False, extra="??", broken=False):
    hand, card, cover, _, points = case
    remaining = [c for c in hand.split() if c != card]
    remaining.insert(remaining.index("KC") + 1, extra)
    marks = [
        (x + shift, 729 if level else y, c) for (x, y), c in zip(points, remaining)
    ]
    return screen(
        piles=[[card, cover]],
        action="done" if cover else "pass",
        fan=marks,
        trump="S",
        broken=broken,
    )


class ExtraCorner(TestCase):
    def test_four_pauses_and_one_action_each(self):
        for case in CASES:
            hand, card, _cover, choice, _ = case
            with self.subTest(card=card):
                m = sent(hand, card)
                first, second, third = fan(case), fan(case, shift=2), fan(case)
                for g in (first, second, third):
                    self.assertIsNone(turns.turn(g))
                    m.observe(g)
                    self.assertTrue(g["verified_fan"])
                    self.assertNotIn("??", g["centers"])
                    self.assertEqual(g["hand"], [c for c in hand.split() if c != card])
                point = (
                    (*second["centers"][choice], *second["throw_target"])
                    if choice
                    else tuple(second["button"])
                )
                play(first, second).assert_called_once_with("new", point, "farm")
                self.assertEqual(m.hand.order, tuple(second["hand"]))

    def test_no_dependency_on_king_rank_or_suit(self):
        for other in ("7D", "KS", "QS", "6C", "9H", "TD"):
            g = fan()
            g["hand"][0] = other
            xy = g["fan_check"]["centers"].pop("KC")
            g["fan_check"]["centers"][other] = xy
            m = sent(CASES[0][0].replace("KC", other), "8C")
            m.observe(g)
            self.assertTrue(g["verified_fan"])
            self.assertEqual(turns.turn(g)[:2], tuple(g["centers"]["8H"]))

    def test_no_guessing_from_a_different_position(self):
        for mode in (
            "rejected",
            "once",
            "no_drag",
            "stock",
            "epoch",
            "out",
            "cover",
            "board",
            "hand",
            "reorder",
            "extra",
            "level",
            "broken",
        ):
            with self.subTest(mode=mode):
                m = sent(
                    CASES[0][0],
                    "8C",
                    rejected=mode == "rejected",
                    count=1 if mode == "once" else 2,
                )
                if mode == "no_drag":
                    m = strategy.TableMemory()
                if mode == "out":
                    m.out.add("QC")
                g = fan(
                    extra="7?" if mode == "extra" else "??",
                    level=mode == "level",
                    broken=mode == "broken",
                )
                if mode == "stock":
                    g["stock_empty"] = True
                if mode == "cover":
                    g["piles"][0][1] = "7C"
                if mode == "board":
                    g["piles"][0][0] = "9C"
                if mode == "hand":
                    g["hand"][2] = "7D"
                if mode == "reorder":
                    g["hand"].reverse()
                m.observe(g, epoch=int(mode == "epoch"))
                self.assertNotIn("verified_fan", g)
                self.assertIsNone(turns.turn(g))

    def test_fresh_mismatch_prevents_action(self):
        m = sent(CASES[0][0], "8C")
        first = fan()
        m.observe(first)
        self.assertIsNotNone(turns.turn(first))
        for fresh in (fan(shift=10), fan(level=True), fan(CASES[3])):
            m.observe(fresh)
            play(first, fresh).assert_not_called()


class FastCover(TestCase):
    hand = "9C QH KH AH 8D JD TS"
    left = "9C KH AH 8D JD TS"

    def test_fast_cover_and_followup_throw_do_not_invent_a_jack(self):
        m = sent(self.hand, "QH")
        m.out.add("JH")
        for _ in range(2):
            g = view(self.left, [["JH", "8S"]], trump="S")
            m.observe(g)
            self.assertEqual(g["piles"], [["QH", "8S"]])
        self.assertIn("QH", m.own.confirmed)
        self.assertNotIn("JH", m.own.board.confirmed)
        self.assertIn("JH", m.out)
        m.played(g, (*g["centers"]["8D"], 805, 960))
        for cover in (None, None, "QS", "QS"):
            g = view(
                "9C KH AH JD TS",
                [["JH", "8S"], ["8D", cover]],
                "done" if cover else "wait",
                trump="S",
            )
            m.observe(g)
            self.assertEqual(g["piles"][0], ["QH", "8S"])
            self.assertNotIn("JH", m.own.board.confirmed)
        self.assertEqual(turns.turn(g), tuple(g["button"]))

    def test_wrong_suit_on_our_cover_is_not_saved(self):
        before = view("JC 8H 9H JH KH QD", [["7C", None]], "take", trump="S")
        m = strategy.TableMemory()
        for _ in range(2):
            m.observe(deepcopy(before))
        m.played(before, (*before["centers"]["JC"], *before["targets"]["7C"]))
        for _ in range(4):
            g = view("8H 9H JH KH QD", [["7C", "JS"]], "wait", trump="S")
            m.observe(g)
            self.assertEqual(g["piles"], [["7C", "JC"]])
            self.assertNotIn("JS", m.pairs | m.own.board.confirmed)

    def test_fast_cover_requires_valid_drag_and_legal_result(self):
        for mode in (
            "rejected",
            "once",
            "hand",
            "stock",
            "epoch",
            "discard",
            "other",
            "illegal",
            "changed",
            "uncovered",
        ):
            with self.subTest(mode=mode):
                m = sent(
                    self.hand,
                    "QH",
                    rejected=mode == "rejected",
                    count=1 if mode == "once" else 2,
                )
                g = view(self.left, [["JH", "8S"]], trump="S")
                if mode == "stock":
                    g["stock_empty"] = True
                if mode == "hand":
                    g["hand"].reverse()
                if mode == "discard":
                    m.out.add("QH")
                if mode == "other":
                    g["piles"][0][0] = "7D"
                if mode == "illegal":
                    g["piles"][0] = ["9H", "TH"]
                if mode == "changed":
                    g["piles"].append(["8D", "KD"])
                if mode == "uncovered":
                    g["piles"] = [["JH", None]]
                m.observe(g, epoch=int(mode == "epoch"))
                self.assertNotIn("own_card", g)
