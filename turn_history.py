"""Track both players' cards and our drags. Never retain frames or touch coordinates."""

import time
from dataclasses import dataclass

from cards import RANKS, SUITS, beats, visible_moves

SETTLE_SECONDS = 4.0


def _card_at(points, xy):
    found = [card for card, point in points.items() if tuple(point) == xy]
    return found[0] if len(found) == 1 else None


def _other_suit(old, seen):
    return old[0] == seen[0] and {old[1], seen[1]} in ({"C", "S"}, {"D", "H"})


def _clean(state):
    if state.get("uncertain", True) or state.get("restored_card"):
        return False
    hand = state.get("hand") or []
    cards = [*hand, *(c for pair in state.get("piles", ()) for c in pair if c)]
    return (
        bool(hand)
        and len(cards) == len(set(cards))
        and all(
            isinstance(c, str) and len(c) == 2 and c[0] in RANKS and c[1] in SUITS
            for c in cards
        )
    )


def _direct_defence(state):
    return (
        state.get("action") == "take"
        and state.get("trump") in tuple(SUITS)
        and isinstance(state.get("stock_empty"), bool)
        and _clean(state)
        and not any(
            state.get(k)
            for k in (
                "cover_only",
                "own_card",
                "restored_table",
                "restored_sources",
                "suspect_cover",
                "discard_conflict",
                "corrected_attack_suit",
                "duplicate_hand",
                "duplicate_defence",
                "isolated_defence",
                "edge_defence",
            )
        )
    )


def _coverable(state):
    return {
        a
        for a, b in state.get("piles", ())
        if b is None and any(beats(c, a, state["trump"]) for c in state["hand"])
    }


def cover_attempts(state, point):
    """Keep identities only for a complete position with several open attacks."""
    if not point or len(point) != 4 or not _direct_defence(state):
        return ()
    open_cards = _coverable(state)
    if len(open_cards) < 2 or state.get("replan", 0) != len(
        state.get("failed_covers", ())
    ):
        return ()
    card = _card_at(state.get("centers", {}), tuple(point[:2]))
    target = _card_at(state.get("targets", {}), tuple(point[2:]))
    if (
        card not in state["hand"]
        or target not in open_cards
        or not beats(card, target, state["trump"])
    ):
        return ()
    return (*state.get("failed_covers", ()), (card, target))


def retry_cover(state, attempts):
    """A settled, unchanged board permits at most one attempt per open target."""
    if not attempts or not _direct_defence(state):
        return False
    open_cards = _coverable(state)
    tried = {target for _, target in attempts}
    if not tried < open_cards or len(tried) != len(attempts):
        return False
    state.update(
        replan=len(attempts), rejected_card=attempts[-1][0], failed_covers=attempts
    )
    return True


@dataclass
class Drag:
    card: str
    target: str | None
    action: str
    hand: tuple
    piles: tuple
    empty: bool | None
    sent: float
    can_replan: bool
    tries: int
    rejected: bool
    verified: bool = False
    visible: int = 0
    unchanged: int = 0
    alternate: str | None = None
    matched_fan: bool = False
    attempts: tuple = ()


class BoardMemory:
    """Direct observations of attacks and their covers during one bout."""

    def __init__(self):
        self.layout = {}
        self.covered = set()
        self.hand = ()
        self.empty = None
        self.role = None
        self.seen = set()
        self.confirmed = set()

    def observe(self, state, drag, discarded):
        action = state.get("action")
        role = {"take": "defend", "pass": "attack", "done": "attack"}.get(action)
        if not state.get("piles") or action == "lead":
            self.__init__()
            return
        if (role and self.role and role != self.role) or self.empty != state.get(
            "stock_empty"
        ):
            self.__init__()
        if role:
            self.role = role
        if state.get("edge_check"):
            self._edge_defence(state, drag, discarded)
        geometry = state.pop("board_check", None)
        if geometry and state.get("uncertain") and role:
            self._restore(state, geometry, drag, discarded)
        # A partial cover elsewhere need not hide a fully visible pair.
        # Never treat the incomplete cover as a new independent observation.
        partial = geometry and state.get("uncertain")
        if partial:
            if (self.hand and tuple(state["hand"]) != self.hand) or any(
                "?" in a or b == "??" for a, b in state["piles"]
            ):
                return
        elif not _clean(state):
            return
        current = {}
        inferred = set(state.get("restored_table", ())) | {state.get("own_card")}
        for a, b in state["piles"]:
            if b and "?" in b:
                previous = self.layout.get(a)
                if previous and not self._matches(b, previous, geometry):
                    return
                b = previous
                inferred.add(b)
            current[a] = b
        if any(b and not beats(b, a, state["trump"]) for a, b in current.items()):
            return
        covered = {a for a, b in state["piles"] if b}
        if not self._extends(current, covered):
            self.seen.clear()
            self.confirmed.clear()
        # A restored symbol is never independent evidence for itself.
        direct = {a for a in current if a not in inferred}
        direct.update(
            b for a, b in current.items() if b and a in direct and b not in inferred
        )
        # A visible cover remains independent evidence even when its lower
        # corner is hidden. Do not count the inferred attack as another read.
        if role == "defend" and state.get("restored_table"):
            direct.update(
                b
                for a, b in current.items()
                if b and a in self.confirmed and a in inferred and b not in inferred
            )
        self.confirmed.update(self.seen & direct)
        self.seen = direct
        self.layout = current
        self.covered = covered
        self.hand = tuple(state["hand"])
        self.empty = state.get("stock_empty")

    def confirmed_pairs(self, state):
        """Only directly confirmed pairs in the same attacking bout."""
        if self.role != "attack" or self.empty != state.get("stock_empty"):
            return set()
        return {
            (a, b) for a, b in self.layout.items() if b and {a, b} <= self.confirmed
        }

    def _edge_defence(self, state, drag, discarded):
        """A single new attack next to clipped but previously verified pairs."""
        check = state.pop("edge_check")
        piles = check["piles"]
        hand = tuple(state["hand"])
        previous = {a: b for a, b in piles if b}
        targets = [a for a, b in piles if not b]
        if (
            state["action"] != "take"
            or not state.get("uncertain")
            or hand != self.hand
            or len(previous) < 2
            or previous != self.layout
            or len(targets) != 1
            or set(targets) != set(check["targets"])
            or not _clean({**state, "piles": piles, "uncertain": False})
            or any(
                not b or not beats(b, a, state["trump"]) for a, b in previous.items()
            )
        ):
            return
        old = {*previous, *previous.values()}
        if not old.union(targets, hand).isdisjoint(discarded) or targets[0][0] not in {
            c[0] for c in old
        }:
            return
        # The last cover can have exactly one clean sighting before the
        # opponent throws in. It must match our verified outgoing gesture.
        proven = self.confirmed.copy()
        if (
            drag
            and drag.verified
            and not drag.rejected
            and drag.card in self.seen
            and previous.get(drag.target) == drag.card
            and tuple(c for c in drag.hand if c != drag.card) == hand
        ):
            proven.add(drag.card)
        if not old <= proven:
            return
        moves = visible_moves(hand, piles, state["trump"], "take")
        if any(m["kind"] == "cover" for m in moves):
            state.update(
                piles=piles,
                centers=check["centers"],
                targets=check["targets"],
                moves=moves,
                cover_only=True,
                cover_cards=list(hand),
                edge_defence=True,
            )

    def _extends(self, current, covered):
        return self.covered <= covered and all(
            a in current and (not b or current[a] == b) for a, b in self.layout.items()
        )

    def _matches(self, code, old, geometry):
        return (
            old
            and old in self.confirmed
            and code.count("?") == 1
            and old[1] in geometry["ink"].get(code, SUITS)
            and all(x == "?" or x == y for x, y in zip(code, old))
        )

    def _covered_attack(self, cover, drag, hand):
        """Match a visible cover to the exact attack in this bout, not its slot."""
        if self.role != "defend" or not cover or "?" in cover:
            return None
        if (
            drag
            and drag.target
            and drag.card == cover
            and drag.action == "take"
            and drag.can_replan
            and drag.verified
            and not drag.rejected
            and drag.target in self.confirmed
            and drag.target in self.layout
            and self.layout[drag.target] in (None, cover)
            and (drag.target, None) in drag.piles
            and drag.empty == self.empty
            and tuple(c for c in drag.hand if c != cover) == hand
        ):
            return drag.target
        matches = [
            a for a, b in self.layout.items() if b == cover and {a, b} <= self.confirmed
        ]
        return matches[0] if len(matches) == 1 else None

    def _restore(self, state, geometry, drag, discarded):
        hand = tuple(state["hand"])
        if not self.confirmed or set(hand) != set(geometry["centers"]):
            return
        changed = hand != self.hand
        if changed and not (
            drag
            and not drag.rejected
            and drag.can_replan
            and drag.hand == self.hand
            and dict(drag.piles) == self.layout
            and hand == tuple(c for c in drag.hand if c != drag.card)
        ):
            return

        fixed, restored, targets = [], [], {}
        for attack, cover in state["piles"]:
            a, b = attack, cover
            if attack == "??":
                a = self._covered_attack(cover, drag, hand)
                if not a:
                    return
                restored.append(a)
            elif "?" in attack:
                options = [
                    c
                    for c, prev in self.layout.items()
                    if self._matches(attack, c, geometry)
                    and (not prev or prev == cover)
                    and c[1] in (state.get("attack_check") or {}).get("ink", SUITS)
                ]
                if len(options) != 1:
                    return
                a = options[0]
                restored.append(a)
            if cover == "??" and self.role == "defend":
                b = self.layout.get(a)
                if not b or not {a, b} <= self.confirmed:
                    return
                restored.append(b)
            elif cover and "?" in cover:
                b = self.layout.get(a)
                if not self._matches(cover, b, geometry):
                    return
                restored.append(b)
            if not b:
                if attack not in geometry["targets"]:
                    return
                targets[a] = geometry["targets"][attack]
            fixed.append([a, b])

        # Match by attack, never by column. A newly inserted pile may shift
        # all the others, but cannot remove a card or replace a known cover.
        current = dict(fixed)
        if not restored or not self._extends(current, {a for a, b in fixed if b}):
            return
        added = current.keys() - self.layout.keys()
        if self.role == "attack":
            if added != ({drag.card} if changed else set()) or (
                changed and drag.target
            ):
                return
        else:
            if changed and (not drag.target or current.get(drag.target) != drag.card):
                return
            if any(current[a] for a in added):
                return
            if any("??" in pair for pair in state["piles"]):
                ranks = {c[0] for a, b in fixed if a not in added for c in (a, b) if c}
                if any(a[0] not in ranks for a in added):
                    return
        trump = state["trump"]
        if (
            not _clean({**state, "uncertain": False, "piles": fixed})
            or any(c in discarded for c in (*hand, *current, *current.values()) if c)
            or any(b and not beats(b, a, trump) for a, b in fixed)
        ):
            return
        for key in ("issue", "attack_check", "throw_suits", "pass_check"):
            state.pop(key, None)
        if state.get("isolated_defence"):
            for key in ("isolated_defence", "cover_only", "cover_cards"):
                state.pop(key, None)
        state.update(
            piles=fixed,
            restored_table=restored,
            uncertain=False,
            centers=geometry["centers"],
            targets=targets,
            button=geometry["button"],
            throw_target=geometry["throw_target"],
            moves=visible_moves(
                hand, fixed, trump, state["action"], transfer=geometry["transfer"]
            ),
        )


class OwnPlays:
    """An API acknowledgement is not proof that the game accepted a card."""

    def __init__(self):
        self.confirmed = set()
        self.pending = None
        self.waiting = False
        self._clear_table()

    def _clear_table(self):
        self.board = BoardMemory()
        self.attacks = set()
        self.covers = {}
        self.layout = ()
        self.remaining = ()

    def sent(self, state, point, *, rejected=False, verified=False):
        self.pending = None
        if len(point) != 4:
            self.board = BoardMemory()
            return
        card = _card_at(state.get("centers", {}), tuple(point[:2]))
        if card is None or card not in state.get("hand", ()):
            return
        target = None
        if state["action"] == "take":
            target = _card_at(state.get("targets", {}), tuple(point[2:]))
            if not target:
                return
        self.pending = Drag(
            card,
            target,
            state["action"],
            tuple(state["hand"]),
            tuple(map(tuple, state["piles"])),
            state.get("stock_empty"),
            time.monotonic(),
            _clean(state),
            state.get("replan", 0),
            rejected,
            verified=verified,
            attempts=cover_attempts(state, point),
        )

    def last_cover(self):
        """A defence to check against new, directly visible pairs in this bout."""
        d = self.pending
        if (
            not d
            or d.action != "take"
            or not d.target
            or d.rejected
            or not isinstance(d.empty, bool)
            or not ((d.verified and d.can_replan) or d.matched_fan)
            or sum(b is None for _, b in d.piles) != 1
            or (d.target, None) not in d.piles
        ):
            return None
        return {
            "hand": [c for c in d.hand if c not in (d.card, "??")],
            "pairs": [[a, d.card if a == d.target else b] for a, b in d.piles],
            "stock_empty": d.empty,
            "proven": [
                [a, b]
                for a, b in d.piles
                if b
                and self.board.layout.get(a) == b
                and {a, b} <= self.board.confirmed
            ],
        }

    def _after_drag(self, hand, state):
        drag = self.pending
        return (
            drag
            and drag.verified
            and drag.can_replan
            and not drag.rejected
            and isinstance(drag.empty, bool)
            and state.get("stock_empty") == drag.empty
            and tuple(c for c in drag.hand if c != drag.card) == hand
        )

    def _verify_fan(self, state, discarded):
        geometry = state.pop("fan_check")
        if (
            state.get("pass_only")
            or not state.get("uncertain")
            or state["action"] not in ("done", "pass")
            or state["hand"].count("??") != 1
        ):
            return
        hand = tuple(c for c in state["hand"] if c != "??")
        piles = tuple(map(tuple, state["piles"]))
        drag = self.pending
        if drag:
            if (
                not self._after_drag(hand, state)
                or drag.target
                or sum(a == drag.card for a, _ in piles) != 1
                or tuple(pair for pair in piles if pair[0] != drag.card) != drag.piles
            ):
                return
        # A third capture may follow two confirmations of the same play.
        elif not (
            self.attacks
            and hand == self.remaining == self.board.hand
            and self.board.empty == state.get("stock_empty")
            and dict(piles) == self.board.layout
            and self.attacks.intersection(self.board.confirmed)
        ):
            return
        trump = state["trump"]
        clean = {**state, "hand": list(hand), "uncertain": False}
        if (
            not _clean(clean)
            or set(geometry["centers"]) != set(hand)
            or not set(hand).isdisjoint(discarded)
            or any(c in discarded for pair in piles for c in pair if c)
            or any(b and not beats(b, a, trump) for a, b in piles)
        ):
            return
        state.pop("pass_check", None)
        state.pop("issue", None)
        state.update(
            **geometry,
            hand=list(hand),
            uncertain=False,
            verified_fan=True,
            moves=visible_moves(hand, piles, trump, state["action"]),
        )

    def _check_departure(self, state, discarded):
        """A quick cover can hide a played corner before the first capture."""
        drag = self.pending
        if (
            not drag
            or not _clean(state)
            or state.get("own_card")
            or not self._after_drag(tuple(state["hand"]), state)
        ):
            return
        piles = tuple(map(tuple, state["piles"]))
        if drag.card in discarded or any(drag.card in pair for pair in piles):
            return
        if drag.target:
            if state["action"] not in ("take", "wait") or len(piles) != len(drag.piles):
                return
            slots = [
                (i, 1)
                for i, (a, b) in enumerate(piles)
                if a == drag.target
                and b
                and (*piles[:i], (a, None), *piles[i + 1 :]) == drag.piles
            ]
        else:
            if state["action"] not in ("done", "wait", "pass"):
                return
            slots = [
                (i, 0)
                for i, (_, b) in enumerate(piles)
                if b and piles[:i] + piles[i + 1 :] == drag.piles
            ]
        if len(slots) != 1:
            return
        i, j = slots[0]
        seen = piles[i][j]
        if seen[1] != drag.card[1] and not _other_suit(seen, drag.card):
            return
        fixed = [list(pair) for pair in piles]
        fixed[i][j] = drag.card
        if any(c in discarded for pair in fixed for c in pair if c) or any(
            b and not beats(b, a, state["trump"]) for a, b in fixed
        ):
            return
        self._replace(state, fixed, seen, drag.card)

    def _aligned(self, hand, piles):
        """Align an existing table with a newly added card without trusting old pixels."""
        if not self.layout:
            return ()
        current = dict(piles)
        if hand == self.remaining:
            if len(piles) == len(self.layout):
                return self.layout
            # While we defend, the opponent can add uncovered attacks.
            known = dict(self.layout)
            if (
                self.covers
                and known.keys() < current.keys()
                and all(not b for a, b in piles if a not in known)
            ):
                return tuple((a, known.get(a)) for a, _ in piles)
            return ()
        drag = self.pending
        if (
            not drag
            or drag.rejected
            or drag.hand != self.remaining
            or hand != tuple(c for c in drag.hand if c != drag.card)
        ):
            return ()
        if drag.target:
            if current.get(drag.target) == drag.card and len(drag.piles) == len(piles):
                return drag.piles
            return ()
        if len(piles) != len(drag.piles) + 1 or drag.card not in current:
            return ()
        # A new pile can be inserted anywhere. Existing pairs retain their order.
        index = next(i for i, (a, _) in enumerate(piles) if a == drag.card)
        return (*drag.piles[:index], (drag.card, None), *drag.piles[index:])

    def visible_attacks(self, state):
        """Which attacks are anchored by our own drag and the remaining hand?"""
        hand = tuple(state.get("hand", ()))
        known = {
            a: b for a, b in self.layout if hand == self.remaining and a in self.attacks
        }
        drag = self.pending
        if (
            drag
            and not drag.target
            and drag.visible
            and not drag.rejected
            and drag.can_replan
            and drag.empty == state.get("stock_empty")
            and hand == tuple(c for c in drag.hand if c != drag.card)
        ):
            known[drag.card] = None
        return known

    def _correct(self, state, hand, piles):
        # Only a single overlapped own corner may change. The rest of the
        # hand, the other attack slots, suit and legal cover anchor the match.
        layout = self._aligned(hand, piles)
        if not layout:
            return
        changes = []
        for i, ((old, previous), (a, b)) in enumerate(zip(layout, piles)):
            if old != a:
                if (
                    old not in self.attacks
                    or not b
                    or (old[1] != a[1] and not (b == previous and _other_suit(old, a)))
                    or not beats(b, old, state["trump"])
                    or state["action"] not in ("wait", "done", "pass")
                ):
                    return
                changes.append((i, 0, a, old))
            if previous and previous != b:
                if (
                    not b
                    or self.covers.get(old) != previous
                    or (b[1] != previous[1] and not _other_suit(previous, b))
                    or not beats(previous, old, state["trump"])
                    or state["action"] not in ("wait", "take")
                ):
                    return
                changes.append((i, 1, b, previous))
        if len(changes) != 1:
            return
        i, j, seen, card = changes[0]
        if card in hand or any(card in pair for pair in piles):
            return
        fixed = [list(pair) for pair in piles]
        fixed[i][j] = card
        if any(b and not beats(b, a, state["trump"]) for a, b in fixed):
            return
        self._replace(state, fixed, seen, card)

    @staticmethod
    def _replace(state, fixed, seen, card):
        targets = dict(state.get("targets", {}))
        if seen in targets:
            targets[card] = targets.pop(seen)
            state["targets"] = targets
        state["piles"] = fixed
        state["own_card"] = card
        state["moves"] = visible_moves(
            state["hand"], fixed, state["trump"], state["action"]
        )

    def _pending_lead(self, state):
        """Remember a possible suit error from the first uncovered frame only."""
        drag = self.pending
        if not drag or drag.action != "lead":
            return None
        # A conflicting observation breaks the sequence. Only a matching wait
        # or a fully verified cover may carry this evidence to the next frame.
        alternate, drag.alternate = drag.alternate, None
        piles = state.get("piles", ())
        if (
            drag.piles
            or drag.rejected
            or not drag.can_replan
            or len(piles) != 1
            or state.get("stock_empty") != drag.empty
            or tuple(state.get("hand", ()))
            != tuple(c for c in drag.hand if c != drag.card)
        ):
            return None
        seen, cover = piles[0]
        if (
            state.get("action") == "wait"
            and not cover
            and not drag.visible
            and _clean(state)
            and _other_suit(drag.card, seen)
        ):
            # Acknowledgement and one wrong corner do not establish the card.
            # Keep this observation out of discard history until a legal cover.
            drag.alternate = seen
            state["uncertain"] = True
            for key in ("button", "targets", "centers"):
                state.pop(key, None)
            return None
        if cover and state.get("attack_check") and seen == alternate:
            return drag.card
        return None

    def _pending_throw_layout(self, hand, piles, state):
        """A throw can be covered before its suit is visible in any frame."""
        drag = self.pending
        if (
            not drag
            or drag.target
            or drag.action not in ("done", "pass")
            or not drag.piles
            or state.get("issue") != "board"
            or len(piles) != len(drag.piles) + 1
            or not self._after_drag(hand, state)
        ):
            return ()
        # Only the new attack may be partial. Keep all previous pairs in order.
        for i, (seen, cover) in enumerate(piles):
            if (
                seen == drag.card[0] + "?"
                and cover
                and "?" not in cover
                and piles[:i] + piles[i + 1 :] == drag.piles
            ):
                return (*drag.piles[:i], (drag.card, None), *drag.piles[i:])
        return ()

    def _restore_attack(self, state, discarded, opening):
        """Recover an obscured own attack after checking all other visible cards."""
        geometry = state.get("attack_check")
        if (
            not geometry
            or not state.get("uncertain")
            or state.get("action") not in ("done", "pass")
            or state.get("restored_card")
        ):
            return
        hand = tuple(state["hand"])
        piles = tuple(map(tuple, state["piles"]))
        pending = self._pending_throw_layout(hand, piles, state)
        layout = (
            ((opening, None),) if opening else pending or self._aligned(hand, piles)
        )
        if not layout or set(geometry["centers"]) != set(hand):
            return
        trump = state["trump"]
        changed = [i for i, (a, _) in enumerate(piles) if a != layout[i][0]]
        if len(changed) != 1:
            return
        i = changed[0]
        old, previous = layout[i]
        seen, cover = piles[i]
        if not cover:
            return
        wrong_suit = (
            _other_suit(old, seen)
            and not beats(cover, seen, trump)
            and seen not in hand
        )
        # 8H/TH can read as JH/TH when TS is added. Both the exact TH
        # cover and the real JH in the unchanged hand must be accounted for.
        duplicate = (
            old[1] == seen[1]
            and seen in hand
            and previous == cover
            and (old, cover) in self.layout
        )
        partial = (
            seen.count("?") == 1
            and all(a == "?" or a == b for a, b in zip(seen, old))
            and old[1] in geometry.get("ink", SUITS)
        )
        if (
            (
                not (opening or pending)
                and (old not in self.attacks or old not in self.confirmed)
            )
            or not (wrong_suit or duplicate or partial)
            or previous not in (None, cover)
            or not beats(cover, old, trump)
            or any(
                pair != layout[j]
                and not (
                    self.pending
                    and pair[0] == self.pending.card
                    and not self.pending.target
                    and layout[j] == (pair[0], None)
                    and pair[0] not in self.attacks
                )
                for j, pair in enumerate(piles)
                if j != i
            )
        ):
            return
        fixed = [list(pair) for pair in piles]
        fixed[i][0] = old
        cards = [*hand, *(card for pair in fixed for card in pair if card)]
        if (
            not _clean({**state, "piles": fixed, "uncertain": False})
            or not set(cards).isdisjoint(discarded)
            or any(b and not beats(b, a, trump) for a, b in fixed)
        ):
            return
        if opening:
            self.pending.alternate = seen
        state.pop("attack_check")
        if pending:
            state.pop("issue", None)
        state.update(
            piles=fixed,
            own_card=old,
            uncertain=False,
            centers=geometry["centers"],
            button=geometry["button"],
            throw_target=geometry["throw_target"],
            moves=visible_moves(hand, fixed, trump, state["action"]),
        )

    def _duplicate_defence(self, state, discarded):
        """Only the isolated single is a target. Never enable the Take button."""
        check = state.pop("duplicate_check")
        hand = tuple(state["hand"])
        piles = [list(pair) for pair in state["piles"]]
        i = check["pair"]
        target, cover = piles[i]
        trump = state["trump"]
        if (
            state["action"] != "take"
            or not state.get("uncertain")
            or state.get("issue") != "duplicate"
            or not cover
            or beats(cover, target, trump)
            or [a for a, b in piles if b is None] != [target]
            or set(check["targets"]) != {target}
            or set(check["centers"]) != set(hand)
            or set(hand).intersection(discarded)
            or any(c in discarded for pair in piles for c in pair if c)
        ):
            return
        # If our previous gesture explains this pair, restore the card we
        # covered. The new attack may already have arrived in the same frame.
        original = None
        drag = self.pending
        if drag and drag.target:
            if (
                drag.rejected
                or drag.empty != state.get("stock_empty")
                or drag.card != cover
                or drag.target == target
                or not beats(cover, drag.target, trump)
            ):
                return
            # A partial pre-drag hand cannot restore the hidden card. It
            # still permits an isolated drag from a newly readable hand.
            if drag.verified and drag.can_replan:
                if not self._after_drag(hand, state):
                    return
                original = drag.target
                prior = dict(drag.piles)
        elif self.board.hand == hand and self.board.empty == state.get("stock_empty"):
            anchors = [
                a
                for a, b in self.board.layout.items()
                if b == cover
                and (
                    (a in self.board.confirmed and b in self.board.confirmed)
                    or (hand == self.remaining and self.covers.get(a) == b)
                )
            ]
            original = anchors[0] if len(anchors) == 1 else None
            prior = self.board.layout
        if original:
            piles[i][0] = original
            current = dict(piles)
            if (
                original in discarded
                or not beats(cover, original, trump)
                or not _clean({**state, "piles": piles, "uncertain": False})
                or any(
                    a not in current or b and current[a] != b for a, b in prior.items()
                )
            ):
                return
        else:
            # No evidence for the old attack. Keep it explicitly unknown
            # and out of learned cards, including discards and pickups.
            piles[i][0] = "??"
        moves = visible_moves(hand, piles, trump, "take")
        if not moves:
            return
        state.update(
            piles=piles,
            centers=check["centers"],
            targets=check["targets"],
            moves=moves,
            duplicate_defence=True,
        )
        if original:
            state.update(restored_table=[original], uncertain=False)
            state.pop("issue", None)
        else:
            state.update(cover_only=True, cover_cards=list(hand), isolated_defence=True)

    def _verify_pass(self, state, discarded):
        """Only release Pass when the entire post-drag hand is accounted for."""
        drag = self.pending
        if (
            not drag
            or drag.rejected
            or not drag.can_replan
            or drag.action not in ("lead", "done")
            or state.get("action") != "pass"
            or not state.get("uncertain")
            or state.get("stock_empty") != drag.empty
            or state.get("moves")
            or state.get("restored_card")
            or any(not b for _, b in drag.piles)
        ):
            return
        remaining = tuple(c for c in drag.hand if c != drag.card)
        if not remaining or tuple(c for c in state["hand"] if c != "??") != remaining:
            return
        # A newly thrown card can be inserted anywhere, but all preceding
        # attacks and covers must remain in order. Never infer an extra rank.
        piles = tuple(map(tuple, state["piles"]))
        new = [b for a, b in piles if a == drag.card]
        if (
            new not in ([None], ["??"])
            or tuple(pair for pair in piles if pair[0] != drag.card) != drag.piles
            or ("??" in state["hand"]) != (new == [None])
            or any(not beats(b, a, state["trump"]) for a, b in drag.piles)
        ):
            return
        visible = {drag.card, *(c for pair in drag.piles for c in pair)}
        if not visible.union(remaining).isdisjoint(discarded):
            return
        ranks = {card[0] for card in visible}
        if any(c[0] in ranks for c in remaining):
            return
        # Keep the original uncertain reading out of hand/discard memory.
        # No card coordinates, Take, or Done become available through this.
        state["pass_only"] = state.pop("pass_check")

    def observe(self, state, *, discarded=()):
        self.waiting = False
        drag = self.pending
        if state.get("duplicate_check"):
            self._duplicate_defence(state, discarded)
        if state.get("pass_check"):
            self._verify_pass(state, discarded)
        if state.get("fan_check"):
            self._verify_fan(state, discarded)
        opening = self._pending_lead(state)
        if state.get("attack_check"):
            self._restore_attack(state, discarded, opening)
        # Validate before learning. Two identical OCR errors must not seed
        # a false opponent response or erase a card from the discard pile.
        self._check_departure(state, discarded)
        if _clean(state) and state.get("piles") and not state.get("own_card"):
            self._correct(
                state, tuple(state["hand"]), tuple(map(tuple, state["piles"]))
            )
        self.board.observe(state, drag, discarded)
        if not _clean(state):
            if drag:
                drag.unchanged = drag.visible = 0
            return
        hand = tuple(state["hand"])
        action = state["action"]
        piles = tuple(map(tuple, state.get("piles", ())))
        if not piles or action == "lead":
            self._clear_table()
        if not drag:
            return
        if drag.card not in hand:
            if drag.rejected:
                self.pending = None
                return
            drag.unchanged = 0
            before = dict(drag.piles)
            current = dict(piles)
            expected = tuple(c for c in drag.hand if c != drag.card)
            if drag.target:
                present = (
                    current.get(drag.target) == drag.card
                    and before.keys() <= current.keys()
                    and action in ("take", "wait")
                )
            else:
                present = current.keys() == before.keys() | {drag.card} and action in (
                    "done",
                    "pass",
                    "wait",
                )
            if (
                not present
                or hand != expected
                or any(b and current.get(a) != b for a, b in drag.piles)
            ):
                self.pending = None
                return
            drag.visible += 1
            if drag.visible >= 2:
                self.confirmed.add(drag.card)
                if drag.target:
                    self.covers[drag.target] = drag.card
                else:
                    self.attacks.add(drag.card)
                self.remaining = hand
                self.layout = piles
                self.pending = None
            return
        drag.visible = 0
        if (
            hand != drag.hand
            or piles != drag.piles
            or state.get("stock_empty") != drag.empty
        ):
            self.pending = None
            return
        if action != drag.action:
            drag.unchanged = 0
            if action != "wait":
                self.pending = None
            return
        # Only a completed transport task with an unchanged, fully readable
        # position can trigger a new decision. Never replay a stored gesture.
        drag.unchanged += 1
        if (
            not drag.can_replan
            or drag.unchanged < 2
            or time.monotonic() - drag.sent < SETTLE_SECONDS
        ):
            self.waiting = True
            return
        if drag.attempts:
            self.waiting = not retry_cover(state, drag.attempts)
            return
        limit = 2 if action in ("done", "pass") else 1
        if drag.tries >= limit:
            self.waiting = True
            return
        state["rejected_card"] = drag.card
        state["replan"] = drag.tries + 1
