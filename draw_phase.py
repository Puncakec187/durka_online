"""Evaluate short draw-phase alternatives without reading the opponent's hand."""

from functools import lru_cache
from math import tanh
from random import Random

from cards import RANKS, SUITS
from endgame import INDEX, _bits

PACK = frozenset(r + s for r in RANKS for s in SUITS)


# Logistic fit on 421,788 solved two-player positions from offline play.
# Positions where the search ran out of nodes were excluded. Separate
# coefficients for each seat capture the value of retaining the lead.
# Features: cards, trumps, rank sums, repeated ranks/suits, plain winners,
# top trumps, unbeatable cards, ranks they unlock, plain duplicates, shared
# ranks, cover count, largest group, short-hand and forced-finishing flags.
_LEAD = (
    -0.0799,
    0.4746,
    0.0248,
    -0.1029,
    0.7594,
    -0.3268,
    0.3,
    -0.7502,
    1.2211,
    -0.4166,
    1.2963,
    0.211,
    -0.695,
    0.475,
    10.2302,
    1.8053,
    0.3876,
    -1.0734,
    -1.244,
    8.2239,
    0.1186,
)
_REPLY = (
    0.2182,
    0.1781,
    -0.0214,
    0.0869,
    -0.4812,
    0.2276,
    0.0975,
    -0.2035,
    -0.5236,
    0.4406,
    -0.8629,
    -0.0641,
    0.5437,
    -0.1414,
    -3.3012,
    -0.6883,
    0.0174,
    1.1114,
    -0.4245,
    -0.5275,
    -0.1548,
)


def _ending_features(cards, other, trumps, same, covers, prices, plain_suits):
    """Features of the remaining hand relative to one sampled opponent."""
    count = cards.bit_count()
    t = (cards & trumps).bit_count()
    suit_sum = trump_sum = controls = tcontrols = 0
    played = groups = plain_groups = width = overlaps = 0
    replies = forcing = won_groups = free = 0
    for c in _bits(cards):
        group = same[c]
        if not played & c:
            played |= group
            groups += 1
            plain_groups += bool(group & cards & ~trumps)
            width = max(width, (group & cards).bit_count())
            overlaps += (other & group).bit_count()
        higher = other & covers[c]
        replies += higher.bit_count()
        if not higher:
            forcing += 1
            if not won_groups & c:
                won_groups |= group
                free += (group & cards).bit_count()
        if c & trumps:
            trump_sum += prices[c] - 25
            tcontrols += not higher
        else:
            suit_sum += prices[c]
            controls += not (higher & ~trumps)
    bulk = count - t - sum(bool(cards & suit) for suit in plain_suits)
    # Keep feature order in sync with the two sets of fitted coefficients.
    return (
        count,
        t,
        suit_sum,
        trump_sum,
        count - groups,
        bulk,
        controls,
        tcontrols,
        forcing,
        free,
        count - t - plain_groups,
        overlaps,
        replies,
        width,
        int(count == 1),
        int(count == 2),
        int(count == 3),
        int(t == 0),
        int(count == t),
        int(count - forcing <= 1),
        max(count - 6, 0),
    )


def _ending_logit(a, b, trumps, same, covers, prices, plain_suits):
    # The last lead wins before the defender can answer.
    if a.bit_count() == 1:
        return 38.0
    x = _ending_features(a, b, trumps, same, covers, prices, plain_suits)
    y = _ending_features(b, a, trumps, same, covers, prices, plain_suits)
    return (
        -0.9187
        + sum(w * f for w, f in zip(_LEAD, x, strict=True))
        + sum(w * f for w, f in zip(_REPLY, y, strict=True))
    )


@lru_cache(maxsize=384)
def advance(
    hand, trump, discarded, known, defending, options, throwing=(), *, held=None
):
    """Sample identical possible draws for each move, reserving a bottom trump."""
    # A seed independent of the deal keeps two verification frames identical.
    n = 32
    table = defending or tuple(c for pair in throwing for c in pair if c)
    unanswered = sum(cover is None for _, cover in throwing)
    taking = bool(unanswered)
    if len(set(hand + table)) != len(hand) + len(table) or not PACK.issuperset(
        hand + table
    ):
        return ()
    available = sorted(PACK.difference(hand, discarded, table))
    if not set(known).issubset(available):
        return ()
    unknown = [c for c in available if c not in known]
    bottom = [c for c in unknown if c[1] == trump]
    # The opponent is normally holding six at the start of the bout.
    # After a pickup this is an estimate, never a proof of card ownership.
    used = (len(defending) + 1) // 2 if defending else len(throwing) - unanswered
    held = max(len(known), 6 - used, held or 0)
    count = len(available) - held
    if not bottom or not 1 <= count <= 20:
        return ()
    bit, same, covers, prices = INDEX[trump]
    trumps = sum(bit[r + trump] for r in RANKS)
    ours = sum(bit[c] for c in hand)
    unseen = sum(bit[c] for c in available)
    board = sum(bit[c] for c in table)
    board_ranks = 0
    for c in table:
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
        samples.append((unseen ^ sum(pile), pile))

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
            return 38 * tanh(
                0.5 * _ending_logit(a, b, trumps, same, covers, prices, plain_suits)
            )
        elif left <= 4:
            stage = (0.114, -0.538, 0.665, 0.034, 0.014, 0.121, -0.038, 0.211, 0.108)
        elif left <= 10:
            stage = (0.179, -0.119, 0.317, 0.018, 0.019, 0.023, -0.039, 0.076, 0.050)
        else:
            stage = (0.073, -0.047, 0.155, 0.004, 0.021, -0.007, -0.008, 0.047, 0.0)
        v = power(a, b, stage) - power(b, a, stage) + stage[0]
        return 38 * tanh(v * 0.5)

    def run(move, op, deck):
        # Finish only this exchange, then evaluate who leads next. The
        # draw order matters most as the stock runs out (last card trump).
        a, b = (op, ours) if defending else (ours, op)
        sign = -1 if defending else 1
        table = board
        ranks = board_ranks
        took = taking
        if defending:
            b ^= move
            table |= move
            ranks |= same[move]
            left = min(6 - used, b.bit_count())
        elif throwing:
            left = min(6 - len(throwing), b.bit_count() - unanswered) if move else 0
        else:
            left = min(6, b.bit_count())

        for i in range(left):
            if i == 0 and not defending:
                c = move
            else:
                choices = a & ranks & ~trumps
                if not choices:
                    break
                c = choices & -choices
            a ^= c
            table |= c
            ranks |= same[c]
            if took:
                continue
            replies = b & covers[c]
            # Allow the defender to save a trump on a high opening card.
            if not replies or (
                table == c
                and not c & trumps
                and not replies & ~trumps
                and prices[c] >= 5
                and b.bit_count() <= 8
            ):
                took = True
                continue
            d = replies & -replies
            b ^= d
            table |= d
            ranks |= same[d]

        if took:
            b |= table
        pos = 0
        while pos < count and a.bit_count() < 6:
            a |= deck[pos]
            pos += 1
        while pos < count and b.bit_count() < 6:
            b |= deck[pos]
            pos += 1
        if not (a and b):
            return sign * (38 if not a else -38)
        if not took:
            a, b = b, a
            sign = -sign
        return sign * value(a, b, count - pos)

    return tuple(sum(run(bit[c] if c else 0, *s) for s in samples) / n for c in options)
