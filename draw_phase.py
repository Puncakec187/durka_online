"""Evaluate short draw-phase alternatives without reading the opponent's hand."""

from functools import lru_cache
from random import Random

from cards import RANKS, SUITS
from endgame import INDEX, _bits

PACK = frozenset(r + s for r in RANKS for s in SUITS)


@lru_cache(maxsize=384)
def advance(hand, trump, discarded, known, defending, options):
    """Sample identical possible draws for each move, reserving a bottom trump."""
    # A seed independent of the deal keeps two verification frames identical.
    # Limit work to 24 samples of four bouts per available move.
    n, depth = 24, 4
    available = sorted(PACK.difference(hand, discarded, defending))
    unknown = [c for c in available if c not in known]
    bottom = [c for c in unknown if c[1] == trump]
    # The opponent is normally holding six at the start of the bout.
    # After a pickup this is an estimate, never a proof of card ownership.
    used = (len(defending) + 1) // 2
    count = len(available) - max(6 - used, len(known))
    if not bottom or not 1 <= count <= 6:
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
        samples.append((unseen ^ sum(pile), pile, i % 3 == 0))

    def value(cards):
        return (
            12 * (cards & trumps).bit_count()
            - 10 * cards.bit_count()
            + sum((prices[c] % 25) for c in _bits(cards))
        )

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
                if not took:
                    replies = b & covers[c]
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
                return direction * 38 * (int(not a) - int(not b))
            if not took:
                a, b = b, a
                direction = -direction
        return direction * max(-35, min(35, value(a) - value(b) + 5))

    return tuple(sum(run(bit[c], *s) for s in samples) / n for c in options)
