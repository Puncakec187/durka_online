"""Evaluate short draw-phase alternatives without reading the opponent's hand."""

from functools import lru_cache
from math import tanh
from random import Random

from cards import RANKS, SUITS
from endgame import INDEX, _bits

PACK = frozenset(r + s for r in RANKS for s in SUITS)


@lru_cache(maxsize=384)
def advance(hand, trump, discarded, known, defending, options):
    """Sample identical possible draws for each move, reserving a bottom trump."""
    # A seed independent of the deal keeps two verification frames identical.
    # Cap both the number of hidden deals and the rollout length.
    n, depth = 24, 2
    available = sorted(PACK.difference(hand, discarded, defending))
    unknown = [c for c in available if c not in known]
    bottom = [c for c in unknown if c[1] == trump]
    # The opponent is normally holding six at the start of the bout.
    # After a pickup this is an estimate, never a proof of card ownership.
    used = (len(defending) + 1) // 2
    # A picked-up pair includes the defender's own cover. Estimate
    # extra cards from the other half, never putting a known card back.
    held = max(len(known), 6 - used + min(4, (len(known) + 1) // 2))
    count = len(available) - held
    if not bottom or not 1 <= count <= 14:
        return ()
    bit, same, covers, prices = INDEX[trump]
    trumps = sum(bit[r + trump] for r in RANKS)
    ours = sum(bit[c] for c in hand)
    unseen = sum(bit[c] for c in available)
    board = sum(bit[c] for c in defending)
    board_ranks = 0
    for c in defending:
        board_ranks |= same[bit[c]]
    rng = Random(107)
    rng.shuffle(bottom)
    samples = []
    for i in range(n):
        last = bottom[i % len(bottom)]
        pile = [
            bit[c] for c in rng.sample([c for c in unknown if c != last], count - 1)
        ]
        pile.append(bit[last])
        # Rotate styles across passes through the possible bottom trumps.
        samples.append((unseen ^ sum(pile), pile, (i + i // len(bottom)) % 3 == 0))

    plain_suits = tuple(sum(bit[r + s] for r in RANKS) for s in SUITS if s != trump)

    def power(cards, other, stage):
        # The fitted coefficients describe a difference in log odds.
        # Count a plain card as a suit winner if only a trump can beat it.
        count = cards.bit_count()
        t = (cards & trumps).bit_count()
        suit_sum = trump_sum = 0
        uniques = allranks = controls = tcontrols = 0
        for c in _bits(cards):
            if not allranks & c:
                uniques += 1
                allranks |= same[c]
            if c & trumps:
                trump_sum += prices[c] - 25
                tcontrols += not (other & covers[c])
            else:
                suit_sum += prices[c]
                controls += not (other & covers[c] & ~trumps)
        repeated_suits = count - t - sum(bool(cards & suit) for suit in plain_suits)
        return (
            stage[1] * count
            + stage[2] * t
            + stage[3] * suit_sum
            + stage[4] * trump_sum
            + stage[5] * (count - uniques)
            + stage[6] * repeated_suits
            + stage[7] * controls
            + stage[8] * tcontrols
        )

    def value(a, b, left):
        # Rounded logistic weights from 1.2M two-player heuristic games.
        # Select by remaining stock after the rollout. This score ranks
        # choices and is not a forecast of the online win rate.
        # Lead, hand size, trumps, plain and trump rank sums, matching
        # ranks, repeated plain suits, plain suit winners, unbeatable trumps.
        if left == 0:
            stage = (1.345, -2.311, 1.743, -0.011, -0.037, 1.146, 0.516, 0.589, 0.263)
        elif left <= 4:
            stage = (0.114, -0.538, 0.665, 0.034, 0.014, 0.121, -0.038, 0.211, 0.108)
        elif left <= 10:
            stage = (0.179, -0.119, 0.317, 0.018, 0.019, 0.023, -0.039, 0.076, 0.050)
        else:
            stage = (0.073, -0.047, 0.155, 0.004, 0.021, -0.007, -0.008, 0.047, 0.0)
        v = power(a, b, stage) - power(b, a, stage) + stage[0]
        return 38 * tanh(v * 0.5)

    def run(move, op, deck, pairs):
        a, b = (op, ours) if defending else (ours, op)
        direction = -1 if defending else 1
        deck_index = 0
        for turn in range(depth):
            table = ranks = 0
            took = False
            left = min(6, b.bit_count())
            if turn == 0 and defending:
                b ^= move
                table = board | move
                ranks = board_ranks | same[move]
                left = min(6 - used, ours.bit_count() - 1)
            for _ in range(left):
                if not a:
                    break
                if not table and turn == 0:
                    c = move
                else:
                    choices = a & ranks if table else a
                    if not choices:
                        break
                    c = choices & -choices
                    if table and c & trumps and deck_index < count:
                        break
                    if not table and (direction == 1 or pairs):
                        c = min(
                            _bits(a),
                            key=lambda x: prices[x] - 5 * (a & same[x]).bit_count(),
                        )
                a ^= c
                table |= c
                ranks |= same[c]
                if not a and deck_index == count:
                    return direction * 38
                if not took:
                    replies = b & covers[c]
                    # Simulate saving a trump on the first high plain attack.
                    if (
                        replies
                        and table == c
                        and not c & trumps
                        and not replies & ~trumps
                        and deck_index < count
                        and prices[c] >= 5
                        and b.bit_count() <= 8
                    ):
                        replies = 0
                    if not replies:
                        took = True
                        continue
                    d = replies & -replies
                    b ^= d
                    table |= d
                    ranks |= same[d]
            if took:
                b |= table
            while deck_index < count and a.bit_count() < 6:
                a |= deck[deck_index]
                deck_index += 1
            while deck_index < count and b.bit_count() < 6:
                b |= deck[deck_index]
                deck_index += 1
            if not (a and b):
                return direction * (38 if not a else -38)
            if not took:
                a, b = b, a
                direction = -direction
        return direction * value(a, b, count - deck_index)

    return tuple(sum(run(bit[c], *s) for s in samples) / n for c in options)
