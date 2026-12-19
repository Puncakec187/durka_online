"""Regression coverage for VSPhone table size, move selection and the one-game loop."""

from itertools import permutations
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import cards
import farm_once as once
import live_turns as turns
import table_view as tv


def state(hand, piles, trump="H"):
    return {
        "phase": "table",
        "action": "take",
        "uncertain": False,
        "trump": trump,
        "hand": hand,
        "piles": piles,
        "centers": {c: [60 + i * 95, 1730] for i, c in enumerate(hand)},
        "targets": {a: [350 + 220 * i, 890] for i, (a, _) in enumerate(piles)},
        "moves": cards.visible_moves(hand, piles, trump, "take"),
        "button": [206, 2100],
    }


class TableRecognition(TestCase):
    def test_phone_buttons_with_same_capital_letter_height(self):
        # Bounds of the four letters observed on the live 1080 x 2220 phone.
        for expected, heights in [
            ("done", (38, 27, 27, 28)),
            ("take", (38, 28, 38, 38)),
            ("unknown", (38, 28, 27, 38)),
        ]:
            mask = np.zeros((999, 486), np.uint8)
            for x, y, w, h in zip(
                (47, 76, 102, 125),
                (22, 32, 32, 33),
                (25, 21, 21, 21),
                heights,
                strict=True,
            ):
                mask[904 + y : 904 + y + h, x : x + w] = 1
            self.assertEqual(tv._button(mask, 899), expected)

    def test_tilted_index_in_large_table_card(self):
        # The 1080 x 2220 phone maps to 486 x 999. Its seven is taller than
        # the previous 39 px limit and its card is taller than 145 px.
        cv = tv.cv
        base = np.full((999, 486, 3), (150, 115, 77), np.uint8)
        cv.rectangle(base, (205, 300), (296, 451), (252, 252, 252), -1)
        cv.polylines(
            base,
            [np.array([[212, 308], [222, 308], [214, 348]])],
            False,
            (46, 52, 231),
            2,
        )
        cv.fillPoly(
            base,
            [np.array([[217, 354], [226, 364], [217, 374], [208, 364]])],
            (46, 52, 231),
        )
        for angle in (-7, -4, 0, 4, 7):
            with self.subTest(angle=angle):
                image = cv.warpAffine(
                    base,
                    cv.getRotationMatrix2D((250, 375), angle, 1),
                    (486, 999),
                    borderValue=(150, 115, 77),
                )
                marks = tv._scan(tv._masks(image), 170, 636, False)
                white = cv.inRange(image, (201, 201, 201), (255, 255, 255))
                self.assertEqual(tv._piles(white, marks), ([["7D", None]], True))

    def test_overlapping_cards(self):
        white = np.zeros((999, 486), np.uint8)
        white[300:451, 205:296] = 255
        white[316:467, 237:328] = 255
        marks = [(215, 308, "7D"), (247, 324, "QD")]
        self.assertEqual(tv._piles(white, marks), ([["7D", "QD"]], True))
        self.assertFalse(tv._piles(white, marks[1:])[1])
        self.assertFalse(tv._piles(white, marks[:1])[1])
        self.assertFalse(tv._piles(white, [])[1])

    def test_only_rightmost_card_visible_is_not_a_complete_hand(self):
        white = np.zeros((999, 486), np.uint8)
        white[735:899, :485] = 255
        self.assertFalse(tv._hand_covered(white, [(365, 696, "AH")], 899))
        self.assertFalse(tv._hand_covered(white, [(18, 738, "8C")], 899))
        white[735:899, :] = 0
        white[735:899, 150:335] = 255
        self.assertTrue(tv._hand_covered(white, [(168, 730, "AH")], 899))


class Defence(TestCase):
    def test_non_trump_before_trump(self):
        g = state(["8C", "KC", "QD", "6H", "AH"], [["7D", None]])
        self.assertEqual(turns.turn(g), (250, 1730, 350, 890))
        g["moves"] = []
        self.assertEqual(turns.turn(g), (250, 1730, 350, 890))

    def test_smallest_cover_and_low_trump(self):
        g = state(["KD", "9D", "8D", "6H"], [["7D", None]])
        self.assertEqual(turns.turn(g), (250, 1730, 350, 890))
        g = state(["KH", "8S", "7H"], [["AD", None]])
        self.assertEqual(turns.turn(g), (250, 1730, 350, 890))

    def test_multiple_targets_use_constrained_card_first(self):
        g = state(["9D", "AH"], [["6S", "8S"], ["7D", None], ["KD", None]])
        self.assertEqual(turns.turn(g), (155, 1730, 790, 890))
        g = state(["9D"], [["6S", "8S"], ["7D", None], ["KD", "AH"]])
        self.assertEqual(turns.turn(g), (60, 1730, 570, 890))

    def test_all_legal_single_card_situations(self):
        pack = [r + s for r in cards.RANKS for s in cards.SUITS]
        for trump in cards.SUITS:
            for card, target in permutations(pack, 2):
                result = turns.turn(state([card], [[target, None]], trump))
                same = card[1] == target[1] and cards.RANKS.index(
                    card[0]
                ) > cards.RANKS.index(target[0])
                wins = same or (card[1] == trump and target[1] != trump)
                self.assertEqual(
                    result,
                    (60, 1730, 350, 890) if wins else (206, 2100),
                    (trump, card, target),
                )

    def test_never_take_if_any_data_missing(self):
        g = state(["6D"], [["7D", None]])
        for override in [
            {"trump": "?"},
            {"uncertain": True},
            {"hand": []},
            {"targets": {}},
            {"centers": {}},
            {"piles": []},
            {"piles": [["??", None]]},
            {"piles": [["7D", "8D"]]},
            {"piles": [["7D", "6C"], ["8S", None]]},
            {"piles": [["7D", None], ["7D", None]]},
            {"hand": ["6D", "9D"]},
            {"hand": ["6D", "6D"]},
        ]:
            with self.subTest(override=override):
                self.assertIsNone(turns.turn({**g, **override}))

    @patch("farm_once.landmarks", return_value=(True, "take", None))
    def test_take_button_does_not_override_an_uncertain_table(self, landmarks):
        g = state(["QD"], [["7D", None]])
        for partial in [
            None,
            {"phase": "unknown"},
            {**g, "uncertain": True},
            {**g, "piles": [["??", None]]},
            {**g, "action": "wait"},
        ]:
            self.assertIsNone(once.move(partial, None))
        self.assertEqual(once.move(g, None), (60, 1730, 350, 890))

    @patch("builtins.print")
    def test_single_game_confirms_before_taking(self, _print):
        def run(second):
            game = object.__new__(once.SingleGame)
            game.verify = Mock()
            game.send = Mock()
            game.started = once.now()
            game.nframes = 2
            game.dealt = True
            game.actions = 0
            one = state(["6C"], [["7D", None]])
            game.frame = Mock(
                side_effect=[
                    ({"game": one}, None),
                    ({"game": second}, None),
                    ({"game": {"phase": "profile"}}, None),
                ]
            )
            with patch("farm_once.landmarks", return_value=(True, "take", None)):
                game.loop()
            return game.send

        run(state(["6C"], [["8D", None]])).assert_not_called()
        run(state(["6C", "8D"], [["7D", None]])).assert_not_called()
        run(state(["6C"], [["7D", None]])).assert_called_once()
