"""Bounded two-player search once the stock is empty. Public cards only."""

from functools import cache, lru_cache

from cards import RANKS, SUITS, beats


def _index(trump):
    cards = sorted(
        (r + s for r in RANKS for s in SUITS),
        key=lambda c: (c[1] == trump, RANKS.index(c[0]), c[1]),
    )
    bit = {c: 1 << i for i, c in enumerate(cards)}
    attacks = {bit[c]: sum(bit[d] for d in cards if d[0] == c[0]) for c in cards}
    covers = {bit[c]: sum(bit[d] for d in cards if beats(d, c, trump)) for c in cards}
    prices = {bit[c]: RANKS.index(c[0]) + 25 * (c[1] == trump) for c in cards}
    return bit, attacks, covers, prices


INDEX = {t: _index(t) for t in SUITS}


class _Limit(Exception):
    pass


def _bits(mask):
    while mask:
        c = mask & -mask
        yield c
        mask ^= c


def _solve(
    us, them, board, choices, trump, slots, defending, taking, mode, budget, pickup
):
    """Scores are from the attacker's perspective, negated on a change of lead."""
    _, same, covers, prices = INDEX[trump]

    def finish(a, b, pile, took, ours):
        if not a:
            return 1 if took or b else 0
        if took:
            rest = b | pile
            return play(a, rest, 0, 0, min(6, rest.bit_count()), False, ours)
        if not b:
            return -1
        return -play(b, a, 0, 0, min(6, a.bit_count()), False, not ours)

    def put(a, b, pile, ranks, room, took, ours, c):
        if not c:
            return finish(a, b, pile, took, ours)
        a ^= c
        pile |= c
        ranks |= same[c]
        replies = 0 if took else b & covers[c]
        if replies:
            if mode and ours:
                replies &= -replies
            worst = 1
            while replies:
                d = replies & -replies
                replies ^= d
                score = play(a, b ^ d, pile | d, ranks | same[d], room - 1, False, ours)
                if score < worst:
                    worst = score
                    if score == -1:
                        break
            if not (pickup and not ours and worst > -1 and a):
                return worst
            return min(worst, play(a, b, pile, ranks, room - 1, True, ours))
        return play(a, b, pile, ranks, room - 1, True, ours)

    @cache
    def play(a, b, pile, ranks, room, took, ours):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise _Limit
        if not room or not a or not b:
            return finish(a, b, pile, took, ours)
        moves = a & ranks if pile else a
        if mode and not ours:
            lead = moves & -moves
            if mode == 2 and not pile:
                lead = min(
                    _bits(moves),
                    key=lambda c: prices[c] - 4 * (same[c] & a).bit_count(),
                )
            return put(a, b, pile, ranks, room, took, ours, lead)
        best = -1
        while moves and best < 1:
            c = moves & -moves
            moves ^= c
            best = max(best, put(a, b, pile, ranks, room, took, ours, c))
        if pile and best < 1:
            best = max(best, finish(a, b, pile, took, ours))
        return best

    ranks = 0
    for bit in _bits(board):
        ranks |= same[bit]
    try:
        if defending:
            return tuple(
                -play(
                    them, us ^ c, board | c, ranks | same.get(c, 0), slots, not c, False
                )
                for c in choices
            )
        return tuple(
            put(us, them, board, ranks, slots, taking, True, c) for c in choices
        )
    except _Limit:
        return ()
    finally:
        play.cache_clear()


@lru_cache(maxsize=512)
def _values(us, them, board, choices, trump, slots, defending, taking, models, pickup):
    return tuple(
        _solve(
            us,
            them,
            board,
            choices,
            trump,
            slots,
            defending,
            taking,
            model,
            budget,
            pickup and model,
        )
        for model, budget in models
    )


# Model 0 explores all lead/cover choices assuming the defender covers
# whenever possible. Models 1 and 2 try a cheap lead and a paired lead
# respectively. Both let us deliberately take to preserve a winning reply.
# Each node budget is independent. A cutoff discards that entire model.
MODELS = ((0, 2500), (1, 16000), (2, 8000))
PICKUP = True
WEIGHTS = (2, 2, 1)


def scores(
    hand, them, trump, options, table=(), *, defending=False, taking=False, slots=None
):
    if len(hand) + len(them) > 18 or not (1 <= len(them) <= 12) or len(hand) > 12:
        return {}
    bit = INDEX[trump][0]
    seen = (*hand, *them, *table)
    if (
        len(set(seen)) != len(seen)
        or not all(c in bit for c in seen)
        or any(c is not None and c not in hand for c in options)
    ):
        return {}
    us, op, board = (sum(bit[c] for c in cards) for cards in (hand, them, table))
    if slots is None:
        slots = (
            min(6 - (len(table) + 1) // 2, len(hand) - 1)
            if defending
            else min(6, len(them))
        )
    if slots < 0:
        return {}
    choices = tuple(bit[c] if c else 0 for c in options)
    results = _values(
        us, op, board, choices, trump, slots, defending, taking, MODELS, PICKUP
    )
    if not any(results):
        return {}
    return {
        c: sum(w * r[i] for w, r in zip(WEIGHTS, results) if r)
        for i, c in enumerate(options)
    }
