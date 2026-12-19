"""Local headless two-player, 36-card benchmark. No phone or game traffic."""

from random import Random

RANKS = "6789TJQKA"
SUITS = "CDHS"


def beats(card, target, trump):
    return (card[1] == target[1] and RANKS.index(card[0]) > RANKS.index(target[0])) or (
        card[1] == trump and target[1] != trump
    )


def cover_suits(hand, piles, trump, allowed=SUITS):
    """Legal suits for one covered card with a known rank, for throw-ins only."""
    if not hand or not piles or len(piles) > 6 or trump not in tuple(SUITS):
        return ""
    seen = set()
    unknown = None

    def add(card):
        if (
            not isinstance(card, str)
            or len(card) != 2
            or card[0] not in RANKS
            or card[1] not in SUITS
            or card in seen
        ):
            return False
        seen.add(card)
        return True

    if not all(add(c) for c in hand):
        return ""
    for pair in piles:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return ""
        attack, cover = pair
        if not add(attack):
            return ""
        if cover is None:
            continue
        if (
            isinstance(cover, str)
            and len(cover) == 2
            and cover[0] in RANKS
            and cover[1] == "?"
        ):
            if unknown is not None:
                return ""
            unknown = attack, cover[0]
        elif not add(cover) or not beats(cover, attack, trump):
            return ""
    if unknown is None:
        return ""
    attack, rank = unknown
    return "".join(
        s
        for s in SUITS
        if s in allowed and rank + s not in seen and beats(rank + s, attack, trump)
    )


def visible_moves(hand, piles, trump, action, *, transfer=False):
    """Single-card candidates only. Turn, mode and limits must come from the UI."""
    exposed = [attack for attack, cover in piles if cover is None]
    ranks = {card[0] for pair in piles for card in pair if card}
    out = []
    if action == "lead" and not piles:
        out.append({"kind": "lead", "cards": list(hand)})
    elif action == "take" and exposed and trump and trump in SUITS:
        for target in exposed:
            options = [c for c in hand if beats(c, target, trump)]
            if options:
                out.append({"kind": "cover", "target": target, "cards": options})
        if (
            transfer
            and len(exposed) == len(piles)
            and len(ranks) == 1
            and len(piles) < 6
        ):
            options = [c for c in hand if c[0] in ranks]
            if options:
                out.append({"kind": "transfer", "cards": options})
    elif action in ("done", "pass") and piles and len(piles) < 6:
        options = [c for c in hand if c[0] in ranks]
        if options:
            out.append({"kind": "add", "cards": options})
    return out


def choose(hand, trump, *, target=None, table=(), late=False, weak=False, rng=None):
    if target:
        options = [c for c in hand if beats(c, target, trump)]
    elif table:
        ranks = {c[0] for c in table}
        options = [c for c in hand if c[0] in ranks]
    else:
        options = list(hand)
    if not options:
        return None
    if weak:
        return rng.choice(options)

    def cost(c):
        same = sum(other[0] == c[0] for other in hand)
        return (
            (c[1] == trump) * 14
            + RANKS.index(c[0])
            - (same - 1) * (0 if target else 1.5)
        )

    best = min(options, key=cost)
    if not late and table and not target and best[1] == trump:
        return None
    return best


def duel(seed):
    """First player uses a low-card heuristic. Opponent samples legal actions."""
    rnd = Random(seed)
    deck = [r + s for r in RANKS for s in SUITS]
    rnd.shuffle(deck)
    hands = [[deck.pop() for _ in range(6)] for _ in range(2)]
    trump = deck[0][1]
    low = [
        min((RANKS.index(c[0]) for c in h if c[1] == trump), default=99) for h in hands
    ]
    attacker = low.index(min(low)) if min(low) < 99 else rnd.randrange(2)
    first = True
    for _ in range(180):
        defender = 1 - attacker
        a, b = hands[attacker], hands[defender]
        table, took = [], False
        for _ in range(min(5 if first else 6, len(b))):
            card = choose(a, trump, table=table, late=not deck, weak=attacker, rng=rnd)
            if not card:
                break
            a.remove(card)
            table.append(card)
            if took:
                continue
            cover = choose(b, trump, target=card, late=not deck, weak=defender, rng=rnd)
            if cover is None:
                took = True
            else:
                b.remove(cover)
                table.append(cover)
        if took:
            b.extend(table)
        else:
            attacker = defender
            first = False
        for hand in (a, b):
            while deck and len(hand) < 6:
                hand.append(deck.pop())
        if not hands[0] or not hands[1]:
            return int(not hands[0]) - int(not hands[1])
    return 0
