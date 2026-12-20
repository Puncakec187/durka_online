"""Recover a running game from fresh observations, without replaying commands."""

import json
import time
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError

import services
import turn_history
import vsphone
from cards import beats

RECONNECT_SECONDS = 35
NETWORK = (
    services.TemporaryError,
    vsphone.Temporary,
    URLError,
    ConnectionError,
    TimeoutError,
    IncompleteRead,
)


class Disconnected(Exception):
    """The recovery window ended without a usable observation."""


class RetryLater(Disconnected):
    """Only a read timed out. A live worker may keep observing the same game."""


class AwaitingTask(RetryLater):
    """VSPhone responded but has not reported completion."""


class Observation:
    """Match the effect of one touch. No image, coordinates or replay function."""

    def __init__(self, kind, game, point, stage):
        self.kind = kind
        self.stage = stage
        self.hand = frozenset(game.get("hand") or ())
        self.pairs = tuple(map(tuple, game.get("piles") or ()))
        self.trump = game.get("trump")
        self.clean = (
            game.get("phase") == "table"
            and game.get("piles") is not None
            and turn_history._clean(game)
        )
        self.drag = None
        if kind == "drag" and self.clean:
            plays = turn_history.OwnPlays()
            plays.sent(game, point)
            self.drag = plays.pending
        self.first = None
        self.frames = 0
        self.first_delay = None

    def _effect(self, game):
        phase = game.get("phase")
        if self.kind == "profile":
            counters = (game.get("credits"), game.get("coins"))
            if phase == "profile" and all(type(n) is int and n >= 0 for n in counters):
                return counters
            return None
        if self.kind == "back":
            return "open" if phase == "open" else None
        if (
            phase != "table"
            or game.get("piles") is None
            or not turn_history._clean(game)
        ):
            return None
        trump = game.get("trump")
        if trump not in ("H", "D", "C", "S"):
            return None
        hand = frozenset(game["hand"])
        pairs = tuple(map(tuple, game.get("piles") or ()))
        action = game.get("action")
        if action in (None, "ready", "unknown"):
            return None
        signature = (hand, pairs, trump, action)
        if self.kind == "ready":
            return signature if len(hand) == 6 else None
        if not self.clean or self.trump != trump:
            return None
        old = {c for pair in self.pairs for c in pair if c}
        current = {c for pair in pairs for c in pair if c}
        if self.kind == "drag" and self.drag:
            card, target = self.drag.card, self.drag.target
            if hand != self.hand - {card} or not old <= current:
                return None
            if target:
                applied = (target, card) in pairs
            else:
                applied = any(a == card for a, _ in pairs)
            if applied and all((a, b) in pairs for a, b in self.pairs if b):
                return signature
        elif self.kind == "take":
            return signature if old and (self.hand | old) <= hand else None
        # A changed action label alone is insufficient. Verify the next
        # bout with the entire prior hand retained and all old piles gone.
        elif (
            self.kind in ("done", "pass")
            and old
            and not old & (hand | current)
            and self.hand <= hand
            and ((action == "take" and pairs) or (action == "lead" and not pairs))
        ):
            return signature
        return None

    def confirmed(self, stage, receipt, game, epoch):
        # A queued command can still land later. Do not infer completion
        # from a missing response following a known queued/partial state.
        if stage != "missing":
            self.stage = stage
        if not receipt or self.stage not in ("running", "missing"):
            self.first = None
            return False
        value = self._effect(game)
        if value is None:
            self.first = None
            return False
        if self.first and self.first[0] != receipt and self.first[1:] == (epoch, value):
            return True
        self.first = (receipt, epoch, value)
        return False


def classify(error):
    """Return whether recovery is possible and whether dispatch was ruled out."""
    if not isinstance(error, HTTPError):
        return isinstance(error, NETWORK), isinstance(
            error,
            (vsphone.BeforeDispatch, services.RateLimited, services.ConnectionNotMade),
        )
    with error:
        if error.code not in (408, 409, 429, 500, 502, 503, 504):
            return False, False
        # A local 502 can also mean rejected credentials. New versions
        # identify permanent errors, legacy proxies only have a status.
        try:
            data = json.loads(error.read(2048))
        except (ValueError, OSError, IncompleteRead):
            return True, False
        if not isinstance(data, dict):
            return True, False
        return data.get("retryable", True) is True, data.get("not_sent") is True


def position(game):
    # Ignore changing labels, coordinates and card order during an animation.
    throwing = game.get("action") in ("done", "pass")
    # A newly readable hand slot does not prove that a defence reached the pad.
    hand = () if game.get("action") == "take" else tuple(sorted(game.get("hand") or ()))
    return (
        hand,
        tuple(
            sorted(
                (a, b[0] if b and throwing else b or "")
                for a, b in game.get("piles") or ()
            )
        ),
    )


def _readable(game):
    # The turn controller still needs a matching legal move on two frames.
    if game.get("action") == "take" and game.get("cover_only"):
        return bool(game.get("centers") and game.get("targets") and game.get("piles"))
    if game.get("action") == "lead" and game.get("lead_cards"):
        return bool(game.get("centers") and game.get("piles") == [])
    if game.get("action") in ("done", "pass") and game.get(game["action"] + "_only"):
        return bool(game.get("piles"))
    return not game.get("uncertain", True) or (
        game.get("action") in ("done", "pass") and bool(game.get("throw_suits"))
    )


def _full_turn(game):
    """Exact card identities for rechecking an acknowledged gesture. No pixels."""
    if (
        game.get("action") not in ("lead", "take", "done", "pass")
        or not isinstance(game.get("stock_empty"), bool)
        or not turn_history._clean(game)
        or game.get("own_card")
        or game.get("restored_table")
    ):
        return None
    return (
        game["action"],
        tuple(game["hand"]),
        tuple(map(tuple, game["piles"])),
        game["trump"],
        game["stock_empty"],
    )


def _direct_turn(game):
    """Exact visible state, permitting unknown slots only for direct defence."""
    if (
        game.get("phase") != "table"
        or game.get("trump") not in ("S", "H", "D", "C")
        or not isinstance(game.get("stock_empty"), bool)
        or not game.get("hand")
        or game.get("piles") is None
        or any(
            game.get(k)
            for k in (
                "replan",
                "restored_card",
                "restored_sources",
                "own_card",
                "restored_table",
                "isolated_defence",
                "duplicate_hand",
                "duplicate_defence",
                "edge_defence",
            )
        )
    ):
        return None
    if not game.get("uncertain", True):
        return _full_turn(game)
    if (
        game.get("action") != "take"
        or not game.get("cover_only")
        or game.get("issue") not in ("hand", "spacing")
        or not _readable(game)
    ):
        return None
    # Keep every gap in its original slot. An inferred card cannot justify
    # a new gesture and a newly visible corner does not prove a lost swipe.
    known = [c for c in game["hand"] if "?" not in c]
    if not turn_history._clean(
        {"hand": known, "piles": game["piles"], "uncertain": False}
    ):
        return None
    return (
        "take",
        tuple(game["hand"]),
        tuple(map(tuple, game["piles"])),
        game["trump"],
        game["stock_empty"],
    )


class UnconfirmedDrag:
    """A missing response with no task ID. Never retain the touch coordinates."""

    def __init__(self, game, point, receipt):
        self.turn = _direct_turn(game)
        self.card = turn_history._card_at(game.get("centers", {}), tuple(point[:2]))
        self.target = None
        if game.get("action") == "take":
            self.target = turn_history._card_at(
                game.get("targets", {}), tuple(point[2:])
            )
        self.original = receipt
        self.since = time.monotonic()
        self.reads = set()

    def matches(self, game):
        if not self.turn or _direct_turn(game) != self.turn:
            return False
        if (
            not self.card
            or self.card not in game["hand"]
            or not game.get("centers", {}).get(self.card)
        ):
            return False
        if game["action"] != "take":
            return True
        return bool(
            self.target
            and (self.target, None) in self.turn[2]
            and game.get("targets", {}).get(self.target)
            and self.card in game.get("cover_cards", game["hand"])
            and beats(self.card, self.target, game["trump"])
        )

    def observe(self, game, receipt):
        if not receipt or receipt == self.original or not self.matches(game):
            self.reads.clear()
            return False
        if receipt in self.reads:
            return False
        self.reads.add(receipt)
        return (
            len(self.reads) >= 2
            and time.monotonic() - self.since >= turn_history.SETTLE_SECONDS
        )

    def verified(self, game, receipt, point):
        # The controller made a new decision and confirmed it on another
        # capture. Require its source and target identities to agree too.
        return bool(
            receipt
            and receipt != self.original
            and receipt not in self.reads
            and len(self.reads) >= 2
            and self.matches(game)
            and point
            and len(point) == 4
            and turn_history._card_at(game["centers"], tuple(point[:2])) == self.card
            and (
                not self.target
                or turn_history._card_at(game["targets"], tuple(point[2:]))
                == self.target
            )
        )


class Link:
    def __init__(self, check, report, trace=None):
        self.check = check  # Verify ownership and return current online status.
        self.report = report
        self.trace = trace
        self.epoch = 0
        self.previous = None
        self.sent_turn = None
        self.cover_attempts = ()
        self.completed_at = None
        self.interrupted = False
        self.trump = None
        self.candidate = None
        self.unconfirmed = None

    def lost(self, *, quiet=False, reason=None):
        self.epoch += 1
        self.candidate = None
        if self.unconfirmed:
            self.unconfirmed.reads.clear()
        if not self.interrupted and not quiet:
            if self.trace and reason:
                self.trace(reason)
            self.report("Связь с VSPhone прервалась · сверяю экран")
        self.interrupted = True

    def read(self, fetch, *, minimum=0.8, deadline=None, source="кадр"):
        """Retry only a stateless read. No coordinate or command is saved here."""
        if deadline is None:
            deadline = time.monotonic() + RECONNECT_SECONDS
        delay = minimum
        for attempt in range(12):
            if attempt:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                time.sleep(min(delay, left))
                delay = min(max(delay * 2, 1), max(4, minimum))
                if time.monotonic() >= deadline:
                    break
            if self.check():
                try:
                    result = fetch()
                except NETWORK as exc:
                    if not classify(exc)[0]:
                        raise
                    reason = f"{source} · {type(exc).__name__}"
                else:
                    if attempt:
                        self.check()
                    return result
            else:
                reason = "нет актуального статуса телефона"
            self.lost(reason=reason)
        raise RetryLater("Связь с VSPhone не восстановлена · проверьте партию")

    def online(self):
        self.read(lambda: None)

    def dispatch(self, send):
        """Send exactly once. An absent acknowledgement is not proof of failure."""
        try:
            send()
        except NETWORK as exc:
            retry, not_sent = classify(exc)
            if not retry:
                raise
            if not_sent:
                # The controller or provider refused the request. Permit
                # a new decision on the same cards after two fresh observations.
                self.previous = None
            result = "отклонено" if not_sent else "результат неизвестен"
            self.lost(reason=f"касание · {type(exc).__name__} · {result}")
            return False
        return True

    def wait_task(self, query, interval, *, first=None, card_drag=False, defer=False):
        deadline = time.monotonic() + RECONNECT_SECONDS
        stage = "missing"
        for attempt in range(55):
            if time.monotonic() >= deadline:
                break
            time.sleep(first if attempt == 0 and first is not None else interval)
            state = self.read(query, deadline=deadline, source="статус команды")
            if state.get("stage") != "missing":
                stage = state.get("stage", "unknown")
            if defer and state.get("pending") and attempt >= 2:
                # The live monitor owns the controller and can continue polling
                # this exact task while observing the screen. Never resend it.
                raise AwaitingTask(stage)
            if state.get("uncertain") or (defer and state.get("expired")):
                self.lost(reason="нет подтверждения команды")
                return
            if not state["pending"]:
                if not state["done"]:
                    if (
                        card_drag
                        and state.get("rejected") is True
                        and (not self.interrupted or defer)
                    ):
                        self.report("VSPhone отклонил перетаскивание · сверяю стол")
                        return False
                    raise Disconnected("VSPhone не выполнил команду · проверьте стол")
                return True
        raise RetryLater("Нет подтверждения VSPhone · проверьте стол")

    def remember(self, game, point=None):
        self.unconfirmed = None
        self.previous = position(game)
        self.cover_attempts = turn_history.cover_attempts(game, point)
        self.sent_turn = _full_turn(game)
        if (point is not None and len(point) != 4) or (
            game.get("replan") and not self.cover_attempts
        ):
            self.sent_turn = None
        self.completed_at = None
        if game.get("trump") in ("S", "H", "D", "C"):
            self.trump = game["trump"]

    def missing_receipt(self, game, point, receipt):
        if not receipt or len(point) != 4 or self.previous != position(game):
            return
        drag = UnconfirmedDrag(game, point, receipt)
        if drag.matches(game):
            self.unconfirmed = drag
            if self.trace:
                self.trace(
                    f"Нет номера команды · сверяю карту {drag.card} · цель {drag.target or 'стол'}"
                )

    def completed(self):
        # Only a final provider status clears the risk of a late gesture.
        # A timeout, missing receipt or expired task never calls this.
        self.completed_at = time.monotonic()

    def _settled(self, game):
        return (
            self.completed_at is not None
            and time.monotonic() - self.completed_at >= turn_history.SETTLE_SECONDS
            and self.sent_turn is not None
            and self.sent_turn == _full_turn(game)
        )

    def prepare_cover(self, game):
        # A connection loss resets hand memory. Carry only the failed targets
        # across it, and only for a terminal task and the exact same cards.
        return (
            self.interrupted
            and not self.unconfirmed
            and self._settled(game)
            and turn_history.retry_cover(game, self.cover_attempts)
        )

    def confirm(self, game, *, receipt=None, point=None):
        if not self.interrupted:
            return True
        if (
            self.candidate is None
            or not _readable(game)
            or self.candidate != (position(game), game.get("action"), game.get("trump"))
        ):
            return False
        if self.previous == position(game):
            if self.unconfirmed:
                if not self.unconfirmed.verified(game, receipt, point):
                    return False
                if self.trace:
                    self.trace(
                        "Ход не отразился на столе · проверено по трём кадрам · новое решение"
                    )
            elif not self._settled(game):
                return False
            elif self.cover_attempts:
                if not self.prepare_cover(game) or not point or len(point) != 4:
                    return False
                target = turn_history._card_at(
                    game.get("targets", {}), tuple(point[2:])
                )
                if not target or target in {a for _, a in self.cover_attempts}:
                    return False
            # Always use the current capture. Ordinary turns get one recheck.
            game.setdefault("replan", 1)
        self.unconfirmed = None
        self.interrupted = False
        self.report("VSPhone снова на связи · продолжаю партию")
        return True

    def can_play(self, game, *, receipt=None):
        """After a break, a repeated board may still have a command in flight."""
        if not self.interrupted:
            return True
        self.candidate = None
        if self.unconfirmed and not self.unconfirmed.matches(game):
            self.unconfirmed.reads.clear()
        if (
            game.get("phase") != "table"
            or not _readable(game)
            or not game.get("hand")
            or game.get("action") not in ("lead", "take", "done", "pass")
            or game.get("trump") not in ("S", "H", "D", "C")
        ):
            return False
        if self.trump and self.trump != game["trump"]:
            raise Disconnected("После обрыва изменился козырь · проверьте стол")
        if self.previous == position(game):
            if self.unconfirmed:
                if not self.unconfirmed.observe(game, receipt):
                    return False
            elif not self._settled(game) or (
                self.cover_attempts and not self.prepare_cover(game)
            ):
                return False
            game["settled_turn"] = True
        # A second, independently captured board must agree. Any further
        # network failure invalidates this candidate before dispatch.
        self.candidate = (position(game), game["action"], game["trump"])
        return True
