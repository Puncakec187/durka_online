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
    if budget <= 0:
        return ()
    # In mode 3 both players can choose any move, including a pickup.
    # The outcome only depends on the hands and turn, so use one cache
    # key for both seats. Scripted modes need to distinguish the seats.
    exact = mode == 3
    scripted = mode in (1, 2)

    def finish(a, b, pile, took, ours):
        if not a:
            return 1
        if took:
            if not (a & (a - 1)):
                return 1
            rest = b | pile
            return search(a, rest, 0, a, min(6, rest.bit_count()), False, ours)
        if not b:
            return -1
        if not (b & (b - 1)):
            return -1
        return -search(b, a, 0, b, min(6, a.bit_count()), False, exact or not ours)

    def put(a, b, pile, ranks, room, took, ours, c):
        if not c:
            return finish(a, b, pile, took, ours)
        a ^= c
        pile |= c
        ranks |= same[c]
        replies = 0 if took else b & covers[c]
        # With no stock the last attack wins before a reply can be played.
        if not a:
            return 1
        if replies:
            if not (b & (b - 1)):
                return -1
            if scripted and ours:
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
            if not (pickup and (exact or not ours) and worst > -1):
                return worst
            if a & (a - 1):
                return min(worst, play(a, b, pile, ranks, room - 1, True, ours))
            return worst
        return play(a, b, pile, ranks, room - 1, True, ours)

    def play(a, b, pile, ranks, room, took, ours):
        # The attacker cannot draw during this exchange. Keep only the
        # matching cards still in hand as part of the cache key.
        moves = a & ranks
        if not room or not moves or not b:
            return finish(a, b, pile, took, ours)
        # All remaining attacks already match. No defender can empty
        # their hand before the last attack, which wins immediately.
        if moves == a and a.bit_count() <= min(room, b.bit_count()):
            return 1
        # On pickup, leaving at most one card guarantees the next lead
        # against a defender with at least two cards.
        if took and min(moves.bit_count(), room) >= a.bit_count() - 1:
            return 1
        return search(a, b, pile, moves, room, took, ours)

    @cache
    def search(a, b, pile, moves, room, took, ours):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise _Limit
        ranks = moves if pile else 0
        if scripted and not ours:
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
    solved = []
    try:
        for c in choices:
            if defending:
                score = -play(
                    them, us ^ c, board | c, ranks | same.get(c, 0), slots, not c, exact
                )
            else:
                score = put(us, them, board, ranks, slots, taking, True, c)
            solved.append(score)
        return tuple(solved)
    except _Limit:
        # A completed forced win is sufficient even if exploring the next
        # alternative runs out of budget. Never promote a partial branch
        # or infer a win from losses on the other branches.
        if exact and 1 in solved:
            return tuple(1 if v == 1 else 0 for v in solved) + (0,) * (
                len(choices) - len(solved)
            )
        return ()
    finally:
        search.cache_clear()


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
# Model 3 permits either defender to take voluntarily at every step.
# A proven win outranks every combination of scripted outcomes.
# A cutoff only retains complete win proofs from the unrestricted model.
# Its weight must exceed twice the sum of the heuristic weights.
MODELS = ((0, 1200), (1, 8000), (2, 4000), (3, 30000))
PICKUP = True
WEIGHTS = (2, 2, 1, 11)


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
