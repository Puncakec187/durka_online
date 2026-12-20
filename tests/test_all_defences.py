"""Exhaustive decision checks after recognition. No images or device I/O."""

from itertools import permutations
from unittest import TestCase

import cards
import live_turns as turns

# Independent rule oracle: do not inherit rank order or legality from the bot.
RANKS = "6789TJQKA"
SUITS = "SHDC"
DECK = tuple(rank + suit for suit in SUITS for rank in RANKS)


def frame(hand, attack, trump, shift=0):
    piles = [[attack, None]]
    return {
        "phase": "table",
        "action": "take",
        "hand": hand,
        "piles": piles,
        "trump": trump,
        "stock_empty": len(hand) == 1,
        "uncertain": False,
        "centers": {c: [60 + 80 * i + shift, 1730] for i, c in enumerate(hand)},
        "targets": {attack: [880 - shift, 840]},
        "moves": cards.visible_moves(hand, piles, trump, "take"),
        "button": [204, 2104],
    }


class AllDefences(TestCase):
    def test_all_ordered_pairs_for_every_trump(self):
        cases = covers = 0
        for trump in SUITS:
            for attack, reply in permutations(DECK, 2):
                if attack[1] == reply[1]:
                    legal = RANKS.index(reply[0]) > RANKS.index(attack[0])
                else:
                    legal = reply[1] == trump
                cases += 1
                covers += legal
                context = (trump, attack, reply)
                state = frame([reply], attack, trump)
                fresh = frame([reply], attack, trump, 3)
                expected = (
                    [{"kind": "cover", "target": attack, "cards": [reply]}]
                    if legal
                    else []
                )
                self.assertEqual(state["moves"], expected, context)
                action = turns.turn(state)
                self.assertEqual(
                    action, (60, 1730, 880, 840) if legal else (204, 2104), context
                )
                self.assertEqual(
                    turns.confirm_defence(state, action, fresh),
                    (63, 1730, 877, 840) if legal else (204, 2104),
                    context,
                )
        self.assertEqual((cases, covers), (5040, 1548))

    def test_same_suit_before_trump_in_a_large_hand(self):
        # A low trump appears before the only higher card of the attack suit.
        # Vary that card's position across a twelve-card fan.
        cases = 0
        for trump, suit in permutations(SUITS, 2):
            fillers = [c for c in DECK if c[1] not in (trump, suit)][:10]
            for i, rank in enumerate(RANKS):
                attack = rank + suit
                for higher in RANKS[i + 1 :]:
                    reply = higher + suit
                    slot = 1 + cases % 11
                    hand = ["6" + trump, *fillers]
                    hand.insert(slot, reply)
                    state = frame(hand, attack, trump)
                    fresh = frame(hand, attack, trump, 2)
                    context = (trump, attack, reply, slot)
                    action = turns.turn(state)
                    self.assertEqual(action, (60 + 80 * slot, 1730, 880, 840), context)
                    self.assertEqual(
                        turns.confirm_defence(state, action, fresh),
                        (62 + 80 * slot, 1730, 878, 840),
                        context,
                    )
                    cases += 1
        self.assertEqual(cases, 432)
