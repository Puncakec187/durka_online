"""Reproducible, offline comparison of the real screen policy on paired deals.

Two players, 36 cards, no transfers. Never connects to an account. Perfect
observations are a test of decisions only, not a forecast of online results.
"""

import argparse
from random import Random

from cards import RANKS, SUITS, beats, visible_moves
from live_turns import turn
from strategy import TableMemory


def reference(style, hand, trump, piles, empty, action):
    # Frozen previous policy, and two fixed opponents that conserve trumps.
    options = list(hand)
    if action == "take":
        options = [c for c in hand if beats(c, piles[-1][0], trump)]
    elif piles:
        ranks = {c[0] for pair in piles for c in pair if c}
        options = [c for c in hand if c[0] in ranks]
        if style != "previous" and not empty:
            options = [c for c in options if c[1] != trump]
    if not options:
        return None

    def cost(c):
        value = RANKS.index(c[0])
        if style == "pairs" and not piles:
            value -= 4 * sum(x[0] == c[0] for x in hand)
        return c[1] == trump, value

    return min(options, key=cost)


def decide(player, hand, trump, piles, empty, action):
    if isinstance(player, str):
        return reference(player, hand, trump, piles, empty, action)
    # No opponent cards, draw pile contents or shuffle seed enter the actual strategy.
    view = {
        "phase": "table",
        "hand": hand,
        "piles": piles,
        "action": action,
        "trump": trump,
        "stock_empty": empty,
        "uncertain": False,
        "button": [204, 2104],
        "centers": {c: [i + 1, 1750] for i, c in enumerate(hand)},
        "targets": {a: [400, 900] for a, _ in piles},
        "moves": visible_moves(hand, piles, trump, action),
        "throw_target": [800, 960],
    }
    player.observe(view)
    point = getattr(player, "choose", turn)(view)
    if not point:
        raise AssertionError("Missing decision for a complete position")
    if len(point) == 2:
        if action == "lead" or tuple(view["button"]) != point:
            raise AssertionError("Unexpected tap")
        return None
    if tuple(view["centers"][hand[point[0] - 1]]) != point[:2]:
        raise AssertionError("No matching gesture origin")
    return hand[point[0] - 1]


def duel(seed, left, right, *, limit=180):
    players = [TableMemory() if x == "live" else x for x in (left, right)]
    rng = Random(seed)
    deck = [r + s for r in RANKS for s in SUITS]
    rng.shuffle(deck)
    hands = [[deck.pop() for _ in range(6)] for _ in players]
    trump = deck[0][1]
    low = [
        min((RANKS.index(c[0]) for c in h if c[1] == trump), default=99) for h in hands
    ]
    attacker = low.index(min(low)) if min(low) < 99 else rng.randrange(2)
    first = True
    for _ in range(limit):
        defender = 1 - attacker
        a, b = hands[attacker], hands[defender]
        piles = []
        took = False
        last_observed = 0
        for i in range(min(5 if first else 6, len(b))):
            if not a:
                break
            action = "lead" if not i else "pass" if took else "done"
            card = decide(players[attacker], a, trump, piles, not deck, action)
            last_observed = len(piles)
            if card is None:
                if not i:
                    raise AssertionError("Passed an opening lead")
                break
            if piles and not any(c and c[0] == card[0] for pair in piles for c in pair):
                raise AssertionError("Wrong rank on throw-in")
            a.remove(card)
            # Stock is exhausted. The attack ends the game immediately,
            # even if a defender still has a legal reply.
            if not deck and not a:
                return 1 if attacker == 0 else -1
            piles.append([card, None])
            if not took:
                cover = decide(players[defender], b, trump, piles, not deck, "take")
                if cover is None:
                    took = True
                else:
                    if not beats(cover, card, trump):
                        raise AssertionError("Illegal cover")
                    b.remove(cover)
                    if not deck and not b:
                        return 1 if defender == 0 else -1
                    piles[-1][1] = cover
                    if not isinstance(players[defender], str):
                        players[defender].observe(
                            {
                                "phase": "table",
                                "hand": list(b),
                                "stock_empty": not deck,
                                "action": "wait",
                                "piles": [p[:] for p in piles],
                                "trump": trump,
                                "uncertain": False,
                            }
                        )
        # A capped attack has no further decision, but both players see
        # the final table before it is cleared. Never expose the hidden hand.
        if len(piles) > last_observed and not isinstance(players[attacker], str):
            players[attacker].observe({
                "phase": "table", "hand": list(a), "action": "pass" if took else "done",
                "piles": [p[:] for p in piles], "trump": trump,
                "stock_empty": not deck, "uncertain": False,
            })
        if took:
            b.extend(c for pair in piles for c in pair if c)
        else:
            attacker = defender
            first = False
        for hand in (a, b):
            while deck and len(hand) < 6:
                hand.append(deck.pop())
        if not hands[0] or not hands[1]:
            return 1 if not hands[0] else -1
    return None


def compare(count=1000, start=100000):
    for opponent in ("previous", "careful", "pairs"):
        for candidate in ("previous", "live"):
            outcomes = {1: 0, -1: 0, None: 0}
            for seed in range(start, start + count):
                for reverse in (False, True):
                    pair = (opponent, candidate) if reverse else (candidate, opponent)
                    result = duel(seed, *pair)
                    if reverse and result is not None:
                        result = -result
                    outcomes[result] += 1
            print(
                opponent,
                candidate,
                "W/L/timeout",
                *outcomes.values(),
                f"wins={outcomes[1] / (2 * count):.2%}",
                flush=True,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--deals", type=int, default=1000)
    cli.add_argument("--start", type=int, default=100000)
    opt = cli.parse_args()
    if opt.deals < 1:
        cli.error("Specify a positive number of deals")
    compare(opt.deals, opt.start)
