"""Use public cards only. Memory belongs to one game on one phone."""

from functools import cache
from itertools import combinations, pairwise

import draw_phase
import endgame
import opponent_model
from cards import RANKS, SUITS, beats, visible_moves
from turn_history import OwnPlays

PACK = frozenset(r + s for r in RANKS for s in SUITS)
SEARCH_LIMIT = 1200
# Margin for keeping a trump on high / low attacks, tuned on mirrored deals.
PICKUP_MARGINS = (-2.0, -0.75)
COVER_MARGIN = 0.35
ATTACK_MARGIN = 0.55


class HandMemory:
    """Track card identities, never screen coordinates, within a single deal."""

    def __init__(self):
        self.order = ()
        self.seen = set()
        self.confirmed = set()
        self.expected = None

    def played(self, state, point):
        """Predict the change, then require the next fan to show it."""
        if not self.order or tuple(state.get("hand", ())) != self.order:
            self.__init__()
            return
        if len(point) == 4:
            moved = [
                c
                for c, xy in state.get("centers", {}).items()
                if tuple(xy) == point[:2]
            ]
            if len(moved) != 1 or moved[0] not in self.order:
                self.__init__()
                return
            self.expected = set(self.order) - set(moved)
            self.seen.discard(moved[0])
            self.confirmed.discard(moved[0])
        elif state.get("action") == "take" and tuple(state.get("button", ())) == point:
            table = {c for pair in state["piles"] for c in pair if c}
            self.expected = set(self.order) | table

    def _restore(self, state, hand, table):
        gap = state.get("hand_gap")
        if (
            not isinstance(gap, dict)
            or not self.confirmed
            or state.get("throw_suits")
            or state.get("action") not in ("lead", "take", "done", "pass")
        ):
            return False
        unknown = [i for i, c in enumerate(hand) if c not in PACK]
        if unknown != [gap.get("index")]:
            return False
        index = unknown[0]
        partial = hand[index]
        if len(partial) != 2 or partial.count("?") != 1:
            return False
        expected = set(self.order) if self.expected is None else self.expected
        visible = set(hand) - {partial}
        missing = expected - visible
        if (
            len(expected) != len(hand)
            or len(visible) != len(hand) - 1
            or len(missing) != 1
            or table & expected
            or not table <= PACK
            or set(state.get("centers", {})) != visible
        ):
            return False
        card = next(iter(missing))
        if card not in self.confirmed or any(
            x != "?" and x != y for x, y in zip(partial, card)
        ):
            return False
        # A played card must actually be on the table. An unseen draw is not
        # evidence that a replacement card has the same face as the old one.
        old = set(self.order)
        if not (old - expected) <= table:
            return False
        restored = list(hand)
        restored[index] = card
        if [c for c in restored if c in old] != [
            c for c in self.order if c in expected
        ]:
            return False
        centers = {**state["centers"], card: gap.get("point")}
        points = [centers[c] for c in restored]
        if any(
            not isinstance(p, (list, tuple))
            or len(p) != 2
            or not all(isinstance(v, int) and v > 0 for v in p)
            for p in [*points, gap.get("button")]
        ):
            return False
        if any(b[0] <= a[0] for a, b in pairwise(points)):
            return False
        state["hand"] = restored
        state["centers"] = centers
        state["button"] = gap["button"]
        state["moves"] = visible_moves(
            restored,
            state["piles"],
            state["trump"],
            state["action"],
            transfer=gap.get("transfer", False),
        )
        state["restored_card"] = card
        state["uncertain"] = False
        state.pop("cover_only", None)
        state.pop("cover_cards", None)
        return True

    def _defence_sources(self, state, hand, table):
        """Recover two obscured corners in a confirmed, unchanged large fan."""
        gaps = state.get("defence_gaps")
        if (
            not isinstance(gaps, dict)
            or state.get("action") != "take"
            or len(hand) < 10
            or len(hand) != len(self.order)
            or self.expected is not None
            or not set(self.order) <= self.confirmed
            or not table <= PACK
            or table.intersection(self.order)
        ):
            return
        indices = [i for i, card in enumerate(hand) if card not in PACK]
        if len(indices) != 2 or set(indices) != set(gaps):
            return
        for current, previous in zip(hand, self.order):
            if (
                len(current) != 2
                or current.count("?") > 1
                or any(a != "?" and a != b for a, b in zip(current, previous))
            ):
                return
        centers = dict(state.get("centers", {}))
        if set(centers) != set(hand).intersection(PACK):
            return
        for i in indices:
            centers[self.order[i]] = gaps[i]
        points = [centers[c] for c in self.order]
        if any(
            not isinstance(pt, (tuple, list))
            or len(pt) != 2
            or not all(type(v) is int and v > 0 for v in pt)
            for pt in points
        ) or any(a[0] >= b[0] for a, b in pairwise(points)):
            return
        # This is not a full read. Never allow Take, store inferred cards
        # as another sighting or make them available for attacks.
        moves = visible_moves(self.order, state["piles"], state["trump"], "take")
        if not moves:
            return
        state.update(
            hand=list(self.order),
            centers=centers,
            cover_only=True,
            cover_cards=list(self.order),
            moves=moves,
            restored_sources=[self.order[i] for i in indices],
        )

    def observe(self, state):
        hand = tuple(state.get("hand", ()))
        table = {c for pair in state.get("piles", ()) for c in pair if c}
        if state.get("uncertain", True):
            # A card seen on the table cannot fill a later hole in the fan.
            self.seen.difference_update(table)
            self.confirmed.difference_update(table)
            if state.get("defence_gaps"):
                self._defence_sources(state, hand, table)
                return
            if not self._restore(state, hand, table):
                return
            hand = tuple(state["hand"])
        current = set(hand)
        if (
            not hand
            or len(hand) != len(current)
            or not current <= PACK
            or current & table
            or not table <= PACK
        ):
            self.__init__()
            return
        # During Take the opponent can add cards before our fan changes.
        if self.expected is not None and current == set(self.order):
            if (
                self.expected > current
                and state.get("action") == "wait"
                and self.expected - current <= table
            ):
                self.expected.update(table)
            return
        direct = current - {state.get("restored_card")}
        self.confirmed = (self.confirmed & current) | (self.seen & direct)
        self.seen = direct
        self.order = hand
        self.expected = None


class TableMemory:
    """Track discards and confirmed pickups in one two-player game."""

    def __init__(self):
        self.trump = None
        self.out = set()
        self.known = set()
        self.epoch = None
        self._misses = 0
        self._reset_bout()

    def _reset_bout(self):
        self.role = None
        self.pairs = set()
        self.pickup = set()
        self._taking = {}
        self._opponent_start = 6
        self._tracked_draw = False
        self._replies = {}
        self.belief = opponent_model.Belief()
        self._attacks = set()
        self._defence_hand = set()
        self._attack_hand = set()
        self.hand = HandMemory()
        self.own = OwnPlays()
        self.last_attack = None

    def _count_hand(self, state, role, piles, visible):
        """Track the opponent's size before this bout, independently of gestures."""
        action = state["action"]
        current = dict(piles)
        defending = (
            set(state["hand"]).union(b for _, b in piles if b)
            if role == "defend"
            else set()
        )
        if role and self.role and role != self.role:
            if role == "defend" and self._attack_hand - defending:
                # They covered an extra throw between captures. Do not assign
                # the unseen reply to them a second time in a future deal.
                self.known.clear()
                self._opponent_start = 6
            # A change of lead means each player spent one card per pair.
            # If the last table was missed, drop the excess rather than
            # carrying a stale estimate across a gap in observations.
            if (
                self._attacks
                and self._attacks <= self.pairs
                and len(self.pairs) == 2 * len(self._attacks)
            ):
                self._opponent_start = max(6, self._opponent_start - len(self._attacks))
            else:
                self._opponent_start = 6
            self._attacks.clear()
        if action == "lead":
            # One net extra card per attack. All previous covers return to
            # the defender as part of the pickup, including spent trumps.
            if self.pickup:
                self._opponent_start += len(self._taking)
            elif self._attacks:
                self._opponent_start = 6
            self._attacks.clear()
        elif role and piles:
            if self._attacks and not self._attacks <= current.keys():
                # When we pick up, the new hand contains the original hand
                # (including our covers) plus every attack, even late throws.
                gained = defending - self._defence_hand
                if (
                    role == "defend"
                    and (len(self._defence_hand) >= 6 or (
                        state.get("stock_empty") is True and self._defence_hand
                    ))
                    and self._defence_hand <= defending
                    and self._attacks <= gained
                    and len(gained) <= 6
                ):
                    self._opponent_start = max(6, self._opponent_start - len(gained))
                else:
                    self._opponent_start = 6
            self._attacks = set(current)
        elif action == "wait" and self._attacks and self._attacks <= current.keys():
            self._attacks = set(current)
        if role:
            self._defence_hand = defending
            self._attack_hand = set(state["hand"]) if role == "attack" else set()
        elif action == "wait" and self._attack_hand:
            self._attack_hand.difference_update(a for a, b in piles if b)

        # A final throw may appear only on a Wait frame. Extend a confirmed
        # pickup only if the previous pairs and all uncovered cards persist.
        if action == "pass" or (
            action == "wait"
            and self._taking
            and self._taking.items() <= current.items()
            and all(b is None for a, b in piles if a not in self._taking)
        ):
            self._taking = current
            self.pickup = visible
        elif action == "lead":
            self.known.update(self.pickup)
            self.pickup.clear()
            self._taking.clear()
        elif role:
            self.pickup.clear()
            self._taking.clear()

    def _finish_drag(self, state):
        """A clean return to the lead can skip a final cover or last throw."""
        drag = self.own.pending
        if (
            not drag
            or not drag.verified
            or drag.rejected
            or not drag.can_replan
            or state.get("action") != "lead"
            or state.get("uncertain", True)
            or state.get("piles")
            or state.get("restored_card")
        ):
            return
        hand = set(state.get("hand", ()))
        rest = set(drag.hand) - {drag.card}
        if (
            not hand
            or not rest <= hand <= PACK
            or len(hand) != len(state["hand"])
            or drag.card in hand
            or drag.card in self.out
            or (drag.empty and rest != hand)
        ):
            return
        if drag.action == "pass" and self.role == "attack" and self.pickup:
            if (
                self._taking == dict(drag.piles)
                and not (self.pickup & hand)
                and drag.card[0] in {c[0] for c in self.pickup}
            ):
                self.pickup.add(drag.card)
                self._taking[drag.card] = None
            return
        last = self.own.last_cover()
        if not last or self.role != "defend":
            return
        table = {c for pair in last["pairs"] for c in pair}
        if (
            self.pairs <= table <= PACK
            and not table & (hand | self.out)
            and len(table) == len(last["pairs"]) * 2
            and all(beats(b, a, self.trump) for a, b in last["pairs"])
        ):
            self.pairs.update(table)

    def played(self, state, point, *, rejected=False):
        verified = (
            self.hand.order == tuple(state.get("hand", ()))
            and set(self.hand.order) == self.hand.confirmed
        )
        self.own.sent(state, point, rejected=rejected, verified=verified)
        if not rejected:
            # A spurious ?? after our previous cover must not erase the only
            # evidence of the original fan. This never authorizes a retry.
            drag = self.own.pending
            if (
                drag
                and drag.target
                and state.get("cover_only")
                and drag.hand.count("??") == 1
                and self.hand.expected
                and set(self.hand.expected) == self.hand.confirmed
                and drag.card in self.hand.expected
            ):
                observed = tuple(c for c in drag.hand if c != "??")
                drag.matched_fan = set(
                    observed
                ) == self.hand.expected and observed == tuple(
                    c for c in self.hand.order if c in self.hand.expected
                )
            self.hand.played(state, point)

    def _endgame_pass(self, state, epoch):
        """A missing suit icon cannot undo an empty stock in this same trick."""
        drag = self.own.pending
        if (
            not state.get("pass_check")
            or state.get("action") != "pass"
            or state.get("issue") != "trump"
            or state.get("stock_empty") is not None
            or self.epoch != epoch
            or self.trump not in tuple(SUITS)
            or not drag
            or not drag.verified
            or drag.action != "done"
            or drag.empty is not True
            or self.hand.expected != set(state["hand"])
            or self.hand.expected != self.hand.confirmed
        ):
            return
        # Reuse the normal Pass checks on a copy. Nothing is learned from a
        # partial frame, and the next capture must independently agree.
        probe = dict(state, trump=self.trump, stock_empty=True)
        self.own.observe(probe, discarded=self.out)
        if probe.get("pass_only"):
            state["pass_only"] = state.pop("pass_check")
            state.update(trump=self.trump, stock_empty=True)

    def observe(self, state, *, epoch=0):
        # A short animation can obscure every landmark. Retain only public
        # history, never a pending gesture or a hand that could authorize one.
        if (
            state.get("phase") == "unknown"
            and state.get("action") != "ready"
            and self.epoch == epoch
            and self._misses < 2
        ):
            self._misses += 1
            self._reset_bout()
            return
        if state.get("phase") != "table" or state.get("action") == "ready":
            self.__init__()
            return
        if self.epoch != epoch:
            if self._misses:
                # Lost both the screen and the connection across this gap.
                self.__init__()
            else:
                self._reset_bout()
                self.known.clear()
            self.epoch = epoch
        trump = state.get("trump")
        if trump not in tuple(SUITS):
            if state.get("piles") == [] or state.get("action") == "lead":
                self.own = OwnPlays()
            elif trump == "?":
                self._endgame_pass(state, epoch)
            return
        if self.trump != trump:
            self.__init__()
            self.trump = trump
            self.epoch = epoch
        self._misses = 0
        self._finish_drag(state)
        self.own.observe(state, discarded=self.out)
        if state.get("rejected_card"):
            # The swipe never removed the card. Cancel the expected change.
            self.hand.expected = None
        self.hand.observe(state)
        # Delay an expensive trump for one extra observation only. The
        # normal two-frame check still applies to the actual drag.
        if state.get("action") == "take" and state.get("piles"):
            attack = tuple(tuple(pair) for pair in state["piles"])
            if (
                state.get("cover_only")
                and len(state.get("hand", ())) >= 8
                and attack != self.last_attack
                and not state.get("restored_sources")
            ):
                state["check_trump"] = True
            self.last_attack = attack
        else:
            self.last_attack = None
        # A legal recolouring still cannot bring back a discarded card.
        if (
            state.get("suspect_cover")
            and state.get("throw_suits")
            and any(
                b and b[1] == "?" and b[0] + state["throw_suits"] in self.out
                for _, b in state["piles"]
            )
        ):
            state.pop("throw_suits", None)
            state.pop("button", None)
            state["moves"] = []
        if state.get("uncertain", True):
            if state.get("throw_suits") and not self.out:
                state["attack_limit"] = 5
            return
        hand = state.get("hand", ())
        piles = state.get("piles", ())
        visible = {c for pair in piles for c in pair if c}
        # A player can empty their hand on the sixth card before the refill.
        # Only extend an observed bout, never infer an empty hand from a gap.
        final_table = (
            state.get("stock_empty") is False
            and len(piles) == 6 and len(self._attacks) >= 5
            and self._attacks <= dict(piles).keys() and self.pairs <= visible
            and state["action"] in ("done", "pass", "wait")
        )
        if (
            (not hand and not final_table)
            or not visible.issubset(PACK)
            or not PACK.issuperset(hand)
            or len(set(hand)) != len(hand)
            or not visible.isdisjoint(hand)
            or len(visible) != sum(1 + (b is not None) for a, b in piles)
            or any(b and not beats(b, a, trump) for a, b in piles)
        ):
            # A stale duplicate cannot prove new ownership. Retire a known
            # card as soon as it reappears, even if another index conflicts.
            self.known.difference_update(visible, hand)
            return
        action = state["action"]
        role = {
            "lead": "attack",
            "done": "attack",
            "pass": "attack",
            "take": "defend",
        }.get(action)
        if (
            role == "attack" and self.role == "defend"
            and state.get("stock_empty") is False
            and 0 < len(self._attacks) < (6 if self.out else 5)
            and self._attacks <= self.pairs
            and len(self.pairs) == 2 * len(self._attacks)
            and self.pairs.isdisjoint(hand) and self.pairs.isdisjoint(visible)
        ):
            self.belief.ended_attack(self.pairs, trump)
        self._count_hand(state, role, piles, visible)
        if role and self.role != role:
            self.out.update(self.pairs)
            self.pairs.clear()
            self.role = role
        if action in ("pass", "lead"):
            self.pairs.clear()
        elif piles and self.role and not self.pickup:
            covered = {
                card for a, b in piles if b and beats(b, a, trump) for card in (a, b)
            }
            # A new attack can appear before the Take button. During Wait
            # only extend the same bout. The next role confirms the discard.
            if action != "wait" or self.pairs <= covered:
                self.pairs = covered
        # A pickup hidden by dropped frames can explain an apparent replay.
        # A confirmed own card discarded on a role change, however, cannot
        # be the only reason to throw a matching rank on a later attack.
        conflict = self.out.intersection(visible, self.own.confirmed)
        if conflict and action in ("done", "pass"):
            state["discard_conflict"] = tuple(sorted(conflict))
        self.out.difference_update(visible - conflict, hand)
        self.known.difference_update(self.out, visible, hand)
        if action in ("done", "pass"):
            # Five attacks until the first discard. A pickup alone does not
            # lift the limit. After a memory reset prefer the smaller limit.
            state["attack_limit"] = 6 if self.out - conflict else 5
        state["discarded"] = tuple(sorted(self.out - conflict))
        state["opponent_known"] = tuple(sorted(self.known))
        # Within this deal only. A refusal is weak evidence (they may
        # have no trump). One attack cannot vote twice on successive frames.
        if role == "attack" and state.get("stock_empty") is False and piles:
            attack, cover = piles[0]
            if attack[1] != trump:
                if cover and cover[1] == trump:
                    self._replies[attack] = 2
                elif action == "pass" and cover is None:
                    self._replies[attack] = -1
        if len(self._replies) >= 2:
            state["trump_style"] = max(-2, min(2, sum(self._replies.values())))
        if (
            role and state.get("stock_empty") is False
            and not (conflict or state.get("restored_table") or state.get("suspect_cover"))
        ):
            self.belief.observe(action, piles, trump, self.out.union(hand, visible), self.known)
            state["opponent_belief"] = self.belief.snapshot()
        if role and type(state.get("stock_empty")) is bool:
            spent = (
                len(piles) if role == "defend" else sum(b is not None for a, b in piles)
            )
            held = max(len(self.known), self._opponent_start - spent)
            available = PACK.difference(self.out, hand, visible)
            if not state["stock_empty"]:
                # At least one unseen trump must still be under the stock.
                if (1 <= len(available) - held <= 24
                        and any(c[1] == trump for c in available - self.known)):
                    self._tracked_draw = True
                    state["opponent_count"] = held
            elif self._tracked_draw:
                # The last refill may be short. Larger unexplained hands
                # suggest a missing discard or a pickup between frames.
                state["opponent_count"] = min(len(available), held)


def opening(hand, trump, empty, discarded=(), known=()):
    """Prefer a cheap pair we can actually continue. Save trumps for last."""
    late = empty is True
    pool = [c for c in hand if c[1] != trump] or list(hand)
    ranks = "".join(c[0] for c in (hand if late else pool))
    unavailable = set(discarded).union(hand)

    def score(card):
        rank = RANKS.index(card[0])
        extra = ranks.count(card[0]) - 1
        cost = rank - extra * (8 if late else 6)
        if not late and card[1] != trump:
            # Prefer a suit with fewer cheap answers. Cards the defender
            # demonstrably picked up weigh more than merely unseen cards.
            replies = [
                r + card[1] for r in RANKS[rank + 1 :] if r + card[1] not in unavailable
            ]
            # Prefer short suits and replies that unlock another throw.
            cost += 0.5 * (sum(c[1] == card[1] for c in pool) + len(replies))
            cost += sum(c in known for c in replies)
            cost -= 0.4 * sum(ranks.count(c[0]) for c in replies)
        if (
            late
            and card[1] != trump
            and all(r + card[1] in unavailable for r in RANKS[rank + 1 :])
        ):
            # No known higher card in the same suit can still be in play.
            cost -= 5
        return cost, rank

    return min(pool, key=score)


def _draw_choice(
    hand,
    trump,
    discarded,
    options,
    default,
    *,
    known=(),
    held=None,
    style=0,
    belief=(),
    defending=(),
    throwing=(),
):
    """Prefer the established move unless the same deals favour a different one."""
    if len(options) < 2 or len(hand) > 14 or (not discarded and held is None):
        return default
    # With little history, keep the established opening and legal plain
    # throws. Defensive replies can already use the public attack.
    if not defending and len(discarded) < 4:
        return default
    scores = draw_phase.advance(
        tuple(hand),
        trump,
        tuple(discarded),
        tuple(known),
        tuple(defending),
        tuple(options),
        tuple(map(tuple, throwing)),
        held=held,
        style=style,
        belief=belief,
    )
    if not scores:
        return default

    def utility(item):
        card, value = item
        # The rollout normally conserves trumps. Also price the possibility
        # of an unanswerable trump throw we actually saw them pick up.
        if defending and len(defending) < (11 if discarded else 9):
            dangerous = (c for c in known if c[1] == trump)
            value -= (1.5 + 0.25 * style) * _threats(
                hand, card, trump, defending, dangerous
            )
        return value + (COVER_MARGIN if defending else ATTACK_MARGIN) * (card == default)

    return max(zip(options, scores, strict=True), key=utility)[0]


def throw_in(
    options, hand, trump, empty, taking, *, piles=(), discarded=(),
    known=(), held=None, style=0, belief=(),
):
    card = min(options, key=lambda c: (c[1] == trump, RANKS.index(c[0])))
    # Keep the last trumps during the draw phase. A spare low trump may still
    # press an opponent who is defending, but never donate it after a pickup.
    if (
        empty is False
        and card[1] == trump
        and (taking or card[0] not in "678" or sum(c[1] == trump for c in hand) < 3)
    ):
        return None
    if empty is True and len(hand) == 1:
        return card
    if (
        empty is False
        and piles
        and card[1] != trump
        and taking == any(b is None for _, b in piles)
    ):
        # Compare each plain throw with ending the attack now. An opponent
        # who takes gets the whole table, including their earlier covers.
        choices = [c for c in options if c[1] != trump]
        return _draw_choice(
            hand,
            trump,
            discarded,
            [*choices, None],
            card,
            throwing=piles,
            known=known,
            held=held,
            style=style,
            belief=belief,
        )
    table = tuple(c for pair in piles for c in pair if c)
    if empty is True and discarded and table:
        them = PACK.difference(discarded, hand, table)
        if held is not None and held != len(them):
            # Do not donate a trump on the basis of an impossible hand.
            return None if taking and card[1] == trump else card
        if 1 <= len(them) <= 12:
            free = min(6 - len(piles), len(them) - sum(b is None for a, b in piles))
            if free <= 0:
                return None
            scores = endgame.scores(
                hand, them, trump, [*options, None], table, slots=free, taking=taking
            )
            if not scores and not (taking and card[1] == trump and len(hand) > 1):
                scores = (
                    _continuations(
                        hand,
                        them,
                        trump,
                        [*options, None],
                        table,
                        taking=taking,
                        room=free,
                    )
                    or scores
                )
            if scores:
                # When a pickup is inevitable, don't give away a master trump
                # unless the extra card improves the result or goes out.
                keep = taking and card[1] == trump and len(hand) > 1
                return max(
                    scores,
                    key=lambda c: (
                        scores[c],
                        keep and c is None,
                        c == card,
                        c is not None,
                    ),
                )
    return card


class _SearchLimit(Exception):
    pass


def _continuations(
    hand, unseen, trump, choices, table=(), *, defending=False, taking=False, room=None
):
    """Compare moves under a low-card reply model when full minimax cannot decide.

    Both hand estimates use only public information. Always finish all choices
    to the same depth. A won line under this model is not a guaranteed win.
    """
    if len(hand) + len(unseen) > 20:
        return {}
    us, them, board = map(frozenset, (hand, unseen, table))
    cost = {c: RANKS.index(c[0]) + 12 * (c[1] == trump) for c in us | them | board}
    budget = 1200

    def value(a, b):
        if not a or not b:
            return 100 if not a else -100
        edge = sum(cost[c] - 13 for c in a) - sum(cost[c] - 13 for c in b)
        return max(-90, min(90, edge))

    @cache
    def play(a, b, laid, slots, took, ours, depth):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise _SearchLimit
        if not a or not b or (not laid and not depth):
            return value(a, b)
        ranks = {c[0] for c in laid}
        available = (
            sorted(
                (c for c in a if not laid or c[0] in ranks), key=lambda c: (cost[c], c)
            )
            if slots > 0
            else []
        )
        if not ours:
            return place(
                a,
                b,
                laid,
                slots,
                took,
                ours,
                depth,
                available[0] if available else None,
            )
        if laid:
            available.append(None)
        best = -101
        for card in available:
            best = max(best, place(a, b, laid, slots, took, ours, depth, card))
            if best == 100:
                break
        return best

    def place(a, b, laid, slots, took, ours, depth, c):
        if c is None:
            if took:
                return play(
                    a,
                    b | laid,
                    frozenset(),
                    min(6, len(b | laid)),
                    False,
                    ours,
                    depth - 1,
                )
            return -play(b, a, frozenset(), min(6, len(a)), False, not ours, depth - 1)
        replies = (
            [] if took else sorted((d for d in b if beats(d, c, trump)), key=cost.get)
        )
        if not replies:
            return play(a - {c}, b, laid | {c}, slots - 1, True, ours, depth)
        worst = 101
        for d in replies:
            worst = min(
                worst,
                play(a - {c}, b - {d}, laid | {c, d}, slots - 1, False, ours, depth),
            )
            if ours or worst == -100:
                break
        return worst

    try:
        for depth in (6, 2, 1):
            try:
                if defending:
                    slots = min(6 - (len(table) + 1) // 2, len(us) - 1)
                    return {
                        c: -play(
                            them, us - {c}, board | {c}, slots, False, False, depth
                        )
                        for c in choices
                    }
                slots = room if room is not None else min(6, len(them))
                return {
                    c: place(us, them, board, slots, taking, True, depth, c)
                    for c in choices
                }
            except _SearchLimit:
                budget = 300
                play.cache_clear()
        return {}
    finally:
        play.cache_clear()


def _late_scores(
    hand, unseen, trump, choices, table=(), room=None, taking=False, *, defending=False
):
    """Two-player no-draw search. Score only complete searches, never a partial tree."""
    if len(hand) + len(unseen) > 12:
        return {}
    us, them = frozenset(hand), frozenset(unseen)
    board = frozenset(table)
    if room is None:
        room = min(6, len(them))
    budget = SEARCH_LIMIT

    def finish(a, b, laid, took):
        if not a:
            return 1
        if took:
            return play(a, b | laid, frozenset(), min(6, len(b) + len(laid)), False)
        if not b:
            return -1
        return -play(b, a, frozenset(), min(6, len(a)), False)

    def place(a, b, laid, slots, took, c):
        if c is None:
            return finish(a, b, laid, took)
        rest, pile = a - {c}, laid | {c}
        if not took:
            worst = None
            for d in sorted(b):
                if beats(d, c, trump):
                    score = play(rest, b - {d}, pile | {d}, slots - 1, False)
                    if score == -1:
                        return -1
                    worst = score if worst is None else min(worst, score)
            if worst is not None:
                return worst
        return play(rest, b, pile, slots - 1, True)

    @cache
    def play(a, b, laid, slots, took):
        nonlocal budget
        budget -= 1
        if budget < 0:
            raise _SearchLimit
        if not a or not b or slots <= 0:
            return finish(a, b, laid, took)
        best = finish(a, b, laid, took) if laid else -1
        ranks = {c[0] for c in laid}
        for c in sorted(a):
            if best == 1:
                break
            if not laid or c[0] in ranks:
                best = max(best, place(a, b, laid, slots, took, c))
        return best

    try:
        if defending:
            remaining = min(6 - (len(table) + 1) // 2, len(us) - 1)
            return {
                c: -play(them, us - {c}, board | {c}, remaining, False) for c in choices
            }
        return {c: place(us, them, board, room, taking, c) for c in choices}
    except _SearchLimit:
        return {}
    finally:
        play.cache_clear()


def _projection(us, them, trump, first, paired=False, covered=()):
    """Short no-draw continuation assuming a low-card reply, never a source of legal moves."""
    a, b = list(us), list(them)
    ours = not covered
    if covered:
        a, b = b, a
    for depth in range(12):
        table = list(covered) if not depth else []
        took = False
        used = len(table) // 2
        for i in range(used, min(6, len(b) + used)):
            if not a:
                break
            if not i and first:
                card = first
                first = None
            elif not i and (ours or paired):
                card = opening(a, trump, True)
            else:
                ranks = {x[0] for x in table}
                available = [c for c in a if not i or c[0] in ranks]
                if not available:
                    break
                card = min(available, key=lambda c: (c[1] == trump, RANKS.index(c[0])))
            a.remove(card)
            table.append(card)
            if not took:
                options = [c for c in b if beats(c, card, trump)]
                if options:
                    cover = min(
                        options, key=lambda c: (c[1] == trump, RANKS.index(c[0]))
                    )
                    b.remove(cover)
                    table.append(cover)
                else:
                    took = True
        if took:
            b.extend(table)
        if not a or not b:
            score = 1 if not a else -1
            return score if ours else -score
        if not took:
            a, b = b, a
            ours = not ours
    return 0


def _threats(hand, card, trump, defending, possible):
    """Immediate legal throw-ins which the remaining hand could not cover."""
    if not defending or len(defending) >= 11 or len(hand) == 1:
        return 0
    ranks = {c[0] for c in defending} | {card[0]}
    return sum(
        c[0] in ranks and not any(h != card and beats(h, c, trump) for h in hand)
        for c in possible
    )


def _missing_pair(hand, unknown, known, trump, options, defending, default):
    """Average plausible missed discards without treating any one as proven."""
    possible = [c for c in unknown if c not in known]
    hands = []
    for a, b in combinations(possible, 2):
        if beats(a, b, trump) or beats(b, a, trump):
            hands.append(tuple(c for c in unknown if c != a and c != b))
    if not hands or len(hands) * len(options) > 160:
        return default

    def forecast(card):
        rest = [x for x in hand if x != card] if defending else hand
        table = (*defending, card) if defending else ()
        first = None if defending else card
        return sum(_projection(rest, other, trump, first, True, table) for other in hands)

    return max(options, key=lambda c: (forecast(c), c == default))


def _exposure(hand, trump, table, discarded, known, card):
    """Price plain follow-ups by the answers left after this particular cover."""
    if len(hand) == 1 or len(table) >= (11 if discarded else 9):
        return 0
    rest = [c for c in hand if c != card]
    ranks = {c[0] for c in table} | {card[0]}
    available = PACK.difference(hand, table, discarded)
    cost = 0
    for follow in available:
        if follow[0] not in ranks or follow[1] == trump and follow not in known:
            continue
        plain = any(h[1] != trump and beats(h, follow, trump) for h in rest)
        if plain:
            price = 1
        elif any(beats(h, follow, trump) for h in rest):
            price = 3
        else:
            price = 5
        cost += price * (5 if follow in known else 1)
    return cost


def keep_trump(
    hand, trump, attack, discarded, *, known=(), held=None, style=0, belief=()
):
    """Only invoked for a verified first attack with exclusively trump covers."""
    if not (3 <= len(hand) <= 8 and len(discarded) < 24 and attack[1] != trump):
        return False
    baseline = attack[0] in "JQKA"
    if held is None or len(hand) < 6:
        return baseline
    covers = tuple(c for c in hand if c[1] == trump)
    if not covers or len(covers) == len(hand):
        return False
    scores = draw_phase.advance(
        tuple(hand), trump, tuple(discarded), tuple(known), (attack,),
        (*covers, None), held=held, style=style, belief=belief,
    )
    if not scores:
        return baseline
    # Compare taking the whole table, including their matching throws,
    # against each trump on precisely the same hands and draws.
    advantage = scores[-1] - max(scores[:-1])
    return advantage > PICKUP_MARGINS[0 if baseline else 1]


def plan(
    hand,
    trump,
    empty,
    discarded,
    *,
    defending=(),
    options=None,
    known=(),
    held=None,
    style=0,
    belief=(),
    allow_take=False,
):
    """Rank legal actions using public information and the cost of the next reply."""
    if options is None:
        options = hand
        default = opening(hand, trump, empty, discarded, known)
    else:
        pressure = {}
        if empty is False and len(options) > 1:
            pressure = {
                c: _exposure(hand, trump, defending, discarded, known, c)
                for c in options
            }

        default = min(
            options,
            key=lambda c: (
                c[1] == trump,
                _threats(hand, c, trump, defending, known) if known else 0,
                10 * RANKS.index(c[0]) + 9 * pressure.get(c, 0),
            ),
        )
    if empty is False:
        # Never substitute a trump for a legal plain cover or use a
        # speculative result to authorize a voluntary pickup.
        candidates = (
            [c for c in options if c[1] == default[1]] if defending else options
        )
        return _draw_choice(
            hand,
            trump,
            discarded,
            candidates,
            default,
            known=known,
            held=held,
            style=style,
            belief=belief,
            defending=defending,
        )
    if not empty or not discarded or (len(options) < 2 and not allow_take):
        return default
    unknown = sorted(
        PACK.difference(discarded, hand, defending),
        key=lambda c: (c[1] == trump, SUITS.index(c[1]), RANKS.index(c[0])),
    )
    if not 1 <= len(unknown) <= 12 or len(hand) > 12:
        return default

    if held is not None and held != len(unknown):
        # Never choose a voluntary pickup from an inconsistent endgame.
        if held > 0 and len(unknown) - held == 2 and set(known).issubset(unknown):
            return _missing_pair(hand, unknown, known, trump, options, defending, default)
        return default
    choices = [*options, None] if defending and allow_take else options
    results = endgame.scores(
        hand, unknown, trump, choices, defending, defending=bool(defending)
    )
    if results:
        # Equal move scores do not justify a voluntary pickup.
        best = max(results.values())
        winners = [c for c in options if results[c] == best]
        if not winners:
            return None
        if not defending:
            return opening(winners, trump, True, discarded, known)
        return min(
            winners,
            key=lambda c: (
                _threats(hand, c, trump, defending, unknown),
                c[1] == trump,
                RANKS.index(c[0]),
            ),
        )

    estimate = _continuations(
        hand, unknown, trump, options, defending, defending=bool(defending)
    )

    def forecast(c):
        rest = [x for x in hand if x != c] if defending else hand
        table = (*defending, c) if defending else ()
        first = None if defending else c
        return sum(
            _projection(rest, unknown, trump, first, model, table)
            for model in (False, True)
        )

    def score(c):
        threats = _threats(hand, c, trump, defending, unknown)
        return (
            -threats,
            not defending or c[1] != trump,
            estimate.get(c, 0),
            forecast(c),
            c == default,
            c[1] != trump,
            -RANKS.index(c[0]),
        )

    return max(options, key=score)
