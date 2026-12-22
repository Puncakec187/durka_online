"""A device loop per pad. All writes require explicit, current, owner-selected modes."""

import re
import sqlite3
import threading
import time

from PIL import ImageChops, ImageStat

import farm_dialog
import live_turns as vision
import opponents
import phone_link
import phone_setup
import services
import stall_diagnostics
import strategy
import table_view
import vsphone
from cards import beats
from live import (
    LINK_STOP, RECHECK_DEAL, RECHECK_LINK, RECHECK_TIMEOUT, clear_unplayed,
    error_tag, farm_payout, identifier, link_claim, norm, now,
)

BALANCE_INTERVAL = 60
READ_WARNING_SECONDS = 4
TAKE_RECHECK_SECONDS = 6
PROFILE_TAB = (138, 2095)
SETUP_TAB = (940, 2097)
CREATE_TABLE = (823, 1800)
TWO_PLAYERS = (143, 734)
READY = (206, 2100)
BACK = "back"


def balance_due(p):
    seen = p["seen"] or 0
    return p["balance"] is None or not 0 <= now() - seen < BALANCE_INTERVAL


def _counters(view):
    if view.get("phase") != "profile":
        return None
    values = (view.get("credits"), view.get("coins"))
    if all(type(v) is int and v >= 0 for v in values):
        return values
    return None


def stalled_turn(image, raw, context):
    """Retry a blocked farm decision. Never promote a guess into game memory."""
    action = raw.get("action")
    trump = raw.get("trump")
    piles = raw.get("piles")
    hand = raw.get("hand")
    if (
        not context.get("stalled")
        or image is None
        or table_view.cv is None
        or not raw.get("uncertain")
        or raw.get("phase") != "table"
        or raw.get("issue") not in ("hand", "spacing", "duplicate", "board")
        or action not in ("take", "done", "pass")
        or not piles
        or not hand
        or raw.get("moves")
        or not isinstance(raw.get("stock_empty"), bool)
        or trump not in tuple("CDHS")
        or context.get("trump") != trump
        or any(
            raw.get(k)
            for k in (
                "cover_only",
                "throw_suits",
                "take_only",
                "done_only",
                "pass_only",
                "rejected_card",
                "replan",
                "check_trump",
                "failed_covers",
            )
        )
    ):
        return raw
    expected = context.get("expected")
    out = set(context.get("discarded") or ())
    visible = {c for c in hand if c in strategy.PACK}

    # The only board index we can replace is inside an impossible
    # covered pair. Never change a live attack or its position.
    def compatible(board):
        if len(board) != len(piles):
            return False
        changes = 0
        for (a, b), (x, y) in zip(piles, board):
            if (a, b) == (x, y):
                continue
            if not b or not y or (a != x and b != y):
                return False
            if (
                a in strategy.PACK
                and b in strategy.PACK
                and beats(b, a, trump)
                and {a, b}.isdisjoint(out | visible)
            ):
                return False
            changes += 1
        return changes <= 1

    for mode, margin in (
        (table_view.cv.INTER_AREA, 24),
        (table_view.cv.INTER_CUBIC, 8),
        (table_view.cv.INTER_LANCZOS4, 12),
    ):
        alt = table_view.read_table(image, interpolation=mode, ink_margin=margin)
        if (
            not alt
            or alt.get("uncertain", True)
            or any(
                alt.get(k) != raw.get(k)
                for k in ("phase", "action", "stock_empty", "trump")
            )
        ):
            continue
        cards = alt["hand"]
        if cards != hand and not (
            expected and set(cards) == set(expected) and visible.issubset(cards)
        ):
            continue
        board = alt["piles"]
        if not compatible(board) or not out.isdisjoint(set(cards).union(*board)):
            continue
        if not expected or not set(expected).issubset(cards):
            continue
        # Normal move checks, including independent confirmation on a
        # fresh capture, still apply. Do not mix coordinates from frames.
        if action in ("done", "pass"):
            alt["attack_limit"] = raw.get("attack_limit", 6 if out else 5)
        alt["discarded"] = tuple(sorted(out))
        alt["rescanned"] = True
        if vision.turn(alt):
            return alt

    # The attack may legally end even with one occluded card. Only use
    # the measured Done button, never assume a swipe source or destination.
    button = (raw.get("fan_check") or {}).get("button")
    if (
        action == "done"
        and button
        and raw.get("issue") == "hand"
        and len(visible) == len(hand) - 1
        and any("?" in c for c in hand)
        and expected
        and set(expected) == visible
        and all(
            a in strategy.PACK and b in strategy.PACK and beats(b, a, trump)
            for a, b in piles
        )
    ):
        return dict(raw, done_only=button)
    return raw


class Check(Exception):
    pass


class PreviewUnavailable(vsphone.Temporary):
    """A read before the deal can be retried without repeating an action."""


def stop_job(db, p, reason):
    db.sql("UPDATE phones SET guard=1,status=? WHERE id=?", (reason, p["id"]))
    db.log(f"Телефон {p['display_number']} · {p['suffix']} · {reason}", True)
    if p["oid"]:
        db.review(p["oid"], reason)


def note(db, pid, view):
    phase = view["phase"]
    if _counters(view) is not None:
        db.sql(
            "UPDATE phones SET balance=?,seen=?,coins=?,phase=? WHERE id=?",
            (view["credits"], now(), view["coins"], phase, pid),
        )
        msg = f"Профиль · {view['credits']:,} кредитов · {view['coins']} монет".replace(
            ",", " "
        )
    else:
        db.sql("UPDATE phones SET phase=? WHERE id=?", (phase, pid))
        msg = view.get("report") or {
            "profile": "Баланс не подтверждён · повторная проверка",
            "setup": "Настройка стола",
            "registration": "Нужна регистрация",
            "open": "Список открытых игр",
            "private": "Список приватных игр",
        }.get(phase, "Экран не распознан")
    db.views[pid] = (now(), msg)
    return msg


class Port:
    _read_stall = None
    _take_candidate = None
    _diagnostics = None
    _diagnostic_error = False
    _recovery = None
    _observation = None
    _task_result = ""
    _profile_retry = 0
    _setup_wait = None
    _setup_retry_at = 0
    _check_create_at = None
    _create_owner = None
    _skipped_opponent = False
    _inventory_retry = 0.0
    _notice = None
    _notice_sent = 0.0
    _notice_owner = None
    _broken_reads = 0
    _invalid_previews = 0
    _preview_log_at = 0.0

    def __init__(self, db, pid, code):
        if identifier(code) != db.phone(pid)["key"]:
            raise Check("Телефон изменился")
        self.db = db
        self.pid = pid
        if getattr(db, "diagnostics_dir", None):
            self._diagnostics = stall_diagnostics.Recorder(db.diagnostics_dir, pid)
        self.code = code
        self.control = vsphone.Controller(services.vs_request, services.phones)
        if getattr(db, "training_frames", None) is not None:
            self.control.local_observer = self._training_frame
        self.s = {"code": code}
        self.lock = threading.Lock()
        self.last = 0
        self.net = None
        self.last_move = None
        self.last_move_at = 0
        self.deadline = 0
        self.phase = ""
        self.memory = strategy.TableMemory()
        self.saw_hand = False
        self.profile_sent = False
        self.stop = None
        self.match = None
        self.slider_attempt = None
        self.players_attempt = None
        self.unplayed = 0
        self.retry_after = 0
        self.link = phone_link.Link(self._online, self.status, self._link_event)

    def _training_frame(self, source, game):
        if self.phase not in ("playing", "await_deal"):
            return
        try:
            phone = self.db.phone(self.pid)
            if phone and self.db.refs.get(self.pid) == self.code:
                expected = self.memory.hand.expected if self.phase == "playing" else None
                self.db.training_frames.offer(phone, self.phase, source, game, expected)
        except Exception as exc:  # noqa: BLE001 - never fail a turn on a logging error
            if not getattr(self, "_training_error", False):
                self._training_error = True
                try:
                    self.db.log("Ошибка записи учебного кадра · " + type(exc).__name__)
                except sqlite3.Error:
                    pass

    def reset(self):
        if not self.lock.acquire(blocking=False):
            raise ValueError("Телефон занят")
        try:
            phone = self.db.phone(self.pid)
            if not phone["guard"] or phone["oid"]:
                raise ValueError("Сверьте заказ")
            self.net = self.last_move = None
            self.deadline = self.last_move_at = 0
            self.phase = ""
            self._recovery = None
            self._observation = None
            self._task_result = ""
            self._profile_retry = 0
            self._setup_wait = self._check_create_at = None
            self._create_owner = None
            self._setup_retry_at = 0
            self._notice = None
            self._notice_owner = None
            self._notice_sent = self._broken_reads = self._preview_log_at = 0
            self._invalid_previews = 0
            self._clear_stall("reset")
            self.saw_hand = False
            self.profile_sent = False
            self.match = None
            self.slider_attempt = None
            self.players_attempt = None
            self.unplayed = 0
            self._skipped_opponent = False
            self.retry_after = 0
            self.link = phone_link.Link(self._online, self.status, self._link_event)
            self.s = {"code": self.code}
        finally:
            self.lock.release()

    def _capture(self):
        if self.db.refs.get(self.pid) != self.code:
            raise Check("Список телефонов изменился")
        vsphone.wait_for_frame(self.s.get("last_capture", -10))
        f = self.control.frame(self.s, local=True)
        self.last = time.monotonic()
        if (f["width"], f["height"]) != (1080, 2220):
            raise Check("Проверьте размер экрана")
        im = f.pop("image")
        g = f["game"]
        if g["phase"] == "unknown":
            kind = vision.tab(im)
            if kind:
                g = {"phase": kind}
        return f, im, g

    def _online(self):
        """A temporary disconnect may only resume the same active farm job."""
        p = self.db.phone(self.pid)
        if (
            self.db.halt
            or (self.stop is not None and self.stop.is_set())
            or self.db.refs.get(self.pid) != self.code
            or not p
            or p["key"] != identifier(self.code)
            or not p["enabled"]
            or p["guard"]
            or p["job"] != "farm"
            or p["oid"]
            or not p["started"]
        ):
            raise Check("Партия остановлена или телефон изменился")
        match = (p["started"], p["stake"], p["baseline"], p["opponent"])
        if self.match is not None and self.match != match:
            raise Check("Партия изменилась во время восстановления")
        self.match = match
        if self.deadline and now() > self.deadline:
            self._begin_link_check(p, RECHECK_TIMEOUT)
        fresh = p["online"] and now() - self.db.info["vs"] <= 100
        if not fresh and time.monotonic() >= self._inventory_retry:
            self._inventory_retry = time.monotonic() + 5
            self.db.refresh.set()
        return fresh

    def _wait_inventory(self):
        """A missing status is temporary, even while finishing a paused farm."""
        self._online()  # rejects cancelled, expired or replaced jobs
        if self._recovery is None:
            p = self.db.phone(self.pid)
            age = max(0, now() - self.db.info["vs"])
            self._link_event(
                f"Сверяю статус устройства · в сети {int(p['online'])} · данные {age} с"
            )
        self._recover_connection()

    def _fresh_capture(self):
        try:
            frame = self._capture()
        except (vsphone.InvalidPreview, *phone_link.NETWORK) as exc:
            # Even a failed preview GET may invalidate the signed URL. Do
            # not reuse the socket or receipt on the next read. Keep tasks.
            self._notice = None
            self.s.pop("frame", None)
            self.s.pop("preview", None)
            self.control.preview.close()
            if time.monotonic() >= self._preview_log_at:
                self._preview_log_at = time.monotonic() + 30
                self._link_event("чтение кадра · " + error_tag(exc))
            if isinstance(exc, vsphone.InvalidPreview):
                # Only a new signed URL for this farm may be tried. Do not
                # convert a persistently invalid response into an infinite retry.
                self._invalid_previews += 1
                p = self.db.phone(self.pid)
                if self._invalid_previews <= 2 and p["job"] in ("", "farm") and not p["oid"]:
                    raise vsphone.Temporary("Проверяю новый адрес кадра") from exc
            raise
        self._invalid_previews = 0
        return frame

    def capture(self):
        p = self.db.phone(self.pid)
        if p["job"] == "farm" and p["started"] and p["enabled"] and not p["guard"]:
            return self.link.read(self._fresh_capture)
        # A dropped preview before the deal is not a failed command. Only
        # retry a read, never an action, and only on the same live device.
        for delay in (0.65, 1.3, None):
            try:
                return self._fresh_capture()
            except phone_link.NETWORK as exc:
                if (
                    not phone_link.classify(exc)[0]
                    or (not self.db.config()["farm"] and p["job"] != "farm")
                    or self.db.halt
                    or not p["enabled"]
                    or p["guard"]
                    or p["oid"]
                    or p["job"] not in ("", "farm")
                    or (self.deadline and now() > self.deadline and p["job"] != "farm")
                    or (self.stop is not None and self.stop.is_set())
                ):
                    raise
                self.status("Обновляю кадр VSPhone перед раздачей")
                if delay is None or not self.allowed("farm"):
                    self.s.pop("preview", None)
                    self.control.preview.close()
                    raise PreviewUnavailable from exc
                time.sleep(delay)

    def read(self):
        f, im, g = self.capture()
        if g["phase"] == "profile":
            p = self.db.phone(self.pid)
            counters = _counters(g)
            if counters is None:
                g = {
                    "phase": "unconfirmed",
                    "report": "Баланс не виден · проверяю ещё раз",
                }
            elif (
                balance_due(p)
                or p["phase"] != "profile"
                or self.phase
                in (
                    "return_balance",
                    "link_check",
                    "verify_deal",
                    "farm_waiting",
                    "await_deal",
                    "skip_opponent",
                )
                or counters != (p["balance"], p["coins"])
            ):
                # Do not publish a transient OCR value to the allocator or
                # settle a game from just one frame. Use only the newer token.
                f, im, second = self.capture()
                if _counters(second) != counters:
                    g = {
                        "phase": "unconfirmed",
                        "report": "Баланс изменился между кадрами · проверяю ещё раз",
                    }
                else:
                    g = second
        if self.db.refs.get(self.pid) != self.code:
            raise Check("Список телефонов изменился")
        context = None
        if self.phase in ("playing", "await_deal") and g.get("phase") == "table":
            same_deal = self.phase == "playing" and self.memory.epoch == self.link.epoch
            if self.phase == "await_deal":
                self._clear_stall("await_deal")
            elif self.memory.epoch not in (None, self.link.epoch):
                self._clear_stall("reconnect")
            elif g.get("action") in ("wait", "ready"):
                self._clear_stall(g["action"])
            active = (
                self.db.phone(self.pid)
                if g.get("uncertain") or self._diagnostics
                else None
            )
            if active and active["job"] == "farm":
                # Preserve the evidence that was available BEFORE observing
                # this capture. A replay must not learn from the future.
                hand = self.memory.hand
                expected = hand.expected
                if expected is None and len(hand.confirmed) == len(hand.order):
                    expected = hand.confirmed
                context = {
                    "last_cover": self.memory.own.last_cover()
                    if same_deal and g.get("follow_check")
                    else None,
                    "stalled": bool(
                        same_deal
                        and self._read_stall
                        and self._read_stall[0] == active["started"]
                        and time.monotonic() - self._read_stall[1]
                        >= stall_diagnostics.CAPTURE_SECONDS
                    ),
                    "trump": self.memory.trump if same_deal else None,
                    "expected": set(expected)
                    if same_deal and expected is not None
                    else None,
                    "discarded": set(self.memory.out) if same_deal else (),
                    "attacks": self.memory.own.visible_attacks(g)
                    if same_deal
                    else None,
                    "confirmed_pairs": self.memory.own.board.confirmed_pairs(g)
                    if same_deal
                    else (),
                }
                if g.get("uncertain"):
                    fixed = table_view.recover_frame(im, g, **context)
                    if fixed is not g:
                        g = f["game"] = fixed
        if self.phase == "playing":
            self.memory.observe(g, epoch=self.link.epoch)
            if (
                context
                and context["stalled"]
                and g.get("uncertain")
                and not self.link.interrupted
                and not self.memory.own.pending
            ):
                g = f["game"] = stalled_turn(im, g, context)
            self._check_stalled_defence(g)
            if self._diagnostics:
                active = self.db.phone(self.pid)
                if active and active["job"] == "farm" and active["started"]:
                    self._diagnose(
                        "observe",
                        g,
                        self.memory,
                        self.link.epoch,
                        active["started"],
                        im,
                        context,
                    )
                    if g.get("phase") != "table":
                        self._clear_stall("left_table")
            if (
                g.get("restored_card")
                or g.get("restored_sources")
                or g.get("suspect_cover")
                or g.get("own_card")
                or g.get("restored_table")
                or g.get("verified_fan")
                or g.get("duplicate_defence")
                or g.get("pass_only")
            ):
                g["report"] = table_view.report(g)
                if g.get("own_card"):
                    g["report"] += "\nСвоя карта сверена по истории хода."
                if g.get("restored_table"):
                    g["report"] += "\nКарты сверены с историей стола."
                if g.get("verified_fan"):
                    g["report"] += "\nРука сверена с предыдущим ходом."
        note(self.db, self.pid, g)
        return f, im, g

    def allowed(self, kind):
        db = self.db
        p = db.phone(self.pid)
        cfg = db.config()
        if (
            db.halt
            or not p["online"]
            or not p["enabled"]
            or p["guard"]
            or p["job"]
            and p["job"] != ("farm" if kind == "reconcile" else kind)
            or db.refs.get(self.pid) != self.code
            or now() - db.info["vs"] > 100
        ):
            return False
        if db.info.get("vs_error") and not (kind == "farm" and p["started"]):
            # Don't begin a new assignment on a cached inventory.
            return False
        if kind == "reconcile":
            # Only Profile after leaving our unstarted table, never Ready.
            return bool(
                self.phase in ("farm_waiting", "skip_opponent", "verify_deal")
                and self._owns_waiting_table(p)
                and not self._setup_wait
                and p["phase"] in ("open", "setup")
                and p["balance"] == p["baseline"]
            )
        if kind == "balance":
            return bool(
                cfg["farm"]
                and not p["job"]
                and not p["oid"]
                and not p["started"]
                and not p["stake"]
                and p["phase"] in ("open", "setup")
            )
        if p["balance"] is None:
            return False
        if kind == "delivery":
            o = db.order(p["oid"])
            return (
                cfg["delivery"]
                and p["job"] == "delivery"
                and db.can_contact(p["oid"])
                and o["stage"] == "play"
                and o["phone"] == self.pid
            )
        if kind != "farm" or p["oid"]:
            return False
        if self.phase == "farm_waiting":
            return (
                cfg["farm"]
                and p["job"] == "farm"
                and p["balance"] == p["baseline"]
                and self.stake_allowed(cfg, p, p["stake"])
            )
        return cfg["farm"] or bool(p["started"] and p["job"] == "farm")

    def act(self, f, point, kind):
        if kind in ("balance", "reconcile") and point != PROFILE_TAB:
            raise Check("Для обновления баланса доступен только профиль")
        active = kind == "farm" and self.phase in (
            "await_deal",
            "playing",
            "return_balance",
            "link_check",
        )
        if self.phase == "link_check" and (kind != "farm" or point != PROFILE_TAB):
            raise Check("После обрыва доступна только сверка профиля")
        delay = self.control.last_action + 2.22 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if active and self.phase == "playing" and len(self.db.refs) > 1:
            delay = self.db.play_delay()
            if delay > 0:
                time.sleep(delay)
        online = not active or self._online()
        if self.phase == "link_check" and point != PROFILE_TAB:
            # The deadline may have expired during rate limiting.
            return False
        stale = active and time.monotonic() - self.last > 6
        if active and (
            not online
            or stale
            or (
                self.phase == "playing"
                and not self.link.confirm(
                    f["game"], receipt=f.get("frame"), point=point
                )
            )
        ):
            if self.phase == "playing":
                # Not dispatched. Recompute from scratch when the next frame arrives.
                self.last_move = None
                self.link.lost(
                    reason="нет актуального статуса телефона"
                    if not online
                    else "кадр старше 6 с"
                    if stale
                    else "стол изменился при сверке"
                )
                return
            if self.phase in ("return_balance", "link_check"):
                # Nothing was sent. Never repeat Back. The profile can be
                # requested from a newly verified lobby on the next tick.
                if point == PROFILE_TAB:
                    self.profile_sent = False
                self._wait_inventory()
                return
            if self.phase == "await_deal" and point == READY:
                # The Ready gesture was never dispatched on this frame.
                return False
            raise Check("Устаревший кадр · проверьте стол")
        if kind == "reconcile" and (
            time.monotonic() - self.last > 6 or not self.allowed(kind)
        ):
            # Nothing sent. Unlike an uncertain task, a stale profile
            # request can be rebuilt from a new pair of lobby frames.
            self._profile_retry = time.monotonic() + 6
            return False
        if not point or (kind != "reconcile" and not self.allowed(kind)):
            if (
                kind == "farm"
                and self.phase == "farm_waiting"
                and point == CREATE_TABLE
            ):
                return False
            # Defer setup if a shared inventory request just failed. No gesture
            # has been dispatched, so a fresh screen can be evaluated later.
            if kind in ("farm", "balance") and not active and self.db.info.get("vs_error"):
                return False
            # Inventory may have changed between the frame and dispatch checks.
            if (
                active
                and self.phase == "await_deal"
                and point == READY
                and not self._online()
            ):
                return False
            if (
                point
                and active
                and self.phase in ("playing", "return_balance", "link_check")
                and not self._online()
            ):
                if self.phase == "playing":
                    self.last_move = None
                elif point == PROFILE_TAB:
                    self.profile_sent = False
                self._wait_inventory()
                return
            raise Check("Управление остановлено")
        if kind == "farm" and self.phase == "farm_waiting":
            p = self.db.phone(self.pid)
            if point != CREATE_TABLE or not self._owns_waiting_table(p):
                raise Check("Изменилось задание при настройке стола")
            if balance_due(p) or time.monotonic() - self.last > 6:
                return False
        if kind == "farm" and self.phase == "await_deal":
            # A soft pause finishes a dealt game, but cannot start a new one.
            cfg, p = self.db.config(), self.db.phone(self.pid)
            if point == READY and (
                self.db.lobby_owner(self.pid, p["stake"]) is not None
                or self.db.exclusion(self.pid, p["opponent"])
            ):
                return False
            if self.db.info.get("vs_error") or not cfg["farm"] or not self.stake_allowed(cfg, p, p["stake"]):
                if point == READY:
                    return False
                raise Check("Фарм остановлен до готовности · проверьте стол")
        if time.monotonic() - self.last > 6:
            raise Check("Устаревший кадр")
        if point == BACK:
            game = f.get("game") or {}
            skipping = (
                self.phase == "skip_opponent"
                and self._skipped_opponent
                and not self.saw_hand
                and self.db.config()["farm"]
                and game.get("phase") == "table"
                and game.get("action") == "ready"
                and not game.get("hand")
                and not game.get("piles")
            )
            if kind != "farm" or not (
                skipping or self.phase == "return_balance" and self.saw_hand
            ):
                raise Check("Выход доступен только после окончания партии")
        if isinstance(point, str) and point != BACK:
            if kind != "delivery" or not re.fullmatch(r"[0-9]{2,8}", point):
                raise Check("Проверьте код комнаты")
            ack = services.vs_request(
                "inputText", {"padCodes": [self.code], "text": point}
            )
            if isinstance(ack, dict):
                ack = [ack]
            result = vsphone.one(ack, self.code)
            if str(result.get("taskStatus")) == "-1" or int(result["taskId"]) <= 0:
                raise Check("Нет подтверждения ввода")
            self.s["task"] = ({int(result["taskId"])}, time.monotonic())
            self.control.last_action = time.monotonic()
        else:
            data = {"frame": f["frame"], "confirm": True}
            if point == BACK:
                data["action"] = BACK
            else:
                data.update(action="tap", x=point[0], y=point[1])
                if len(point) == 4:
                    data.update(action="swipe", endX=point[2], endY=point[3])
            if active:
                if self.phase == "playing":
                    self.link.remember(f["game"], point)
                if not self.link.dispatch(lambda: self.control.action(self.s, data)):
                    if self.phase == "playing" and self.link.previous is None:
                        self.last_move = None
                    elif self.phase == "playing" and "task" not in self.s:
                        self.link.missing_receipt(f["game"], point, f.get("frame"))
                    if self.phase == "playing":
                        # Reopen the preview without clearing the last move.
                        # Any further action must be confirmed on fresh frames.
                        self._recover_connection()
                    if self.phase == "return_balance" and point == PROFILE_TAB:
                        self._retry_profile_later()
                    return
                try:
                    done = self.link.wait_task(
                        lambda: self.control.task(self.s),
                        0.65,
                        first=0.32 if self.phase == "playing" else None,
                        card_drag=self.phase == "playing" and len(point) == 4,
                        defer=True,
                    )
                except phone_link.AwaitingTask as pending:
                    game = f.get("game") or {}
                    if self.phase == "playing":
                        kind = "drag" if len(point) == 4 else game.get("action")
                    elif self.phase == "await_deal":
                        kind = "ready"
                    else:
                        kind = "back" if point == BACK else "profile"
                    self._observation = phone_link.Observation(
                        kind, game, point, str(pending)
                    )
                    raise
                if (
                    done is None
                    and self.phase == "return_balance"
                    and point == PROFILE_TAB
                ):
                    self._retry_profile_later()
                if self.phase == "playing" and done is not None:
                    self.link.completed()
                    if not self.link.interrupted:
                        self.memory.played(f["game"], point, rejected=done is False)
                        if self._diagnostics and done is True and len(point) == 4:
                            self._diagnose(
                                "acknowledged",
                                self.db.phone(self.pid),
                                self.memory.own.pending,
                            )
                return
            if kind in ("farm", "balance", "reconcile"):
                self._send_setup(data, point)
                return
            self.control.action(self.s, data)
        for _ in range(10):
            time.sleep(0.65)
            state = self.control.task(self.s)
            if not state["pending"]:
                if not state["done"]:
                    raise Check("Команда не выполнена")
                return
        raise Check("Нет подтверждения от VSPhone")

    @staticmethod
    def _setup_owner(p):
        return tuple(
            p[k]
            for k in ("key", "changed", "job", "started", "stake", "baseline", "oid")
        )

    def _owns_waiting_table(self, p):
        return bool(
            p
            and p["job"] == "farm"
            and not p["started"]
            and not p["oid"]
            and p["key"] == identifier(self.code)
            and self._setup_owner(p) == self._create_owner
            and not self.saw_hand
        )

    def _send_setup(self, data, point, *, label=None):
        """Only send once. Before Ready there is no started match for Link._online."""
        p = self.db.phone(self.pid)
        if self._setup_wait or p["oid"] or p["job"] not in ("", "farm"):
            raise Check("Изменилось задание при настройке стола")
        label = label or {
            (BACK,): "выход до раздачи",
            SETUP_TAB: "настройки стола",
            PROFILE_TAB: "профиль",
            TWO_PLAYERS: "число игроков",
            CREATE_TABLE: "создание стола",
        }.get(tuple(point), "ставка")
        start = time.monotonic()
        owner = self._setup_owner(p)
        try:
            self.control.action(self.s, data)
        except phone_link.NETWORK as exc:
            if not phone_link.classify(exc)[0]:
                raise
            # The acknowledgement itself was lost. There is no task to poll.
            self._setup_wait = (owner, label, start, False)
            reason = "нет ответа на касание"
        else:
            self._setup_wait = (owner, label, start, True)
            for _ in range(3):
                time.sleep(0.65)
                if self._poll_setup(initial=True):
                    return
                if self.db.halt or (self.stop and self.stop.is_set()):
                    break
            reason = "жду подтверждения"
        self.s.pop("frame", None)
        self.status(f"VSPhone · {label} · {reason}")
        self.db.log(f"Телефон {p['display_number']} · VSPhone · {label} · {reason}")

    def _poll_setup(self, *, initial=False):
        """Drain this phone's exact task before allowing a fresh decision."""
        owner, label, start, queued = self._setup_wait
        p = self.db.phone(self.pid)
        if (
            self.db.halt
            or (self.stop and self.stop.is_set())
            or not p
            or not p["enabled"]
            or p["guard"]
        ):
            return False
        if self.db.refs.get(self.pid) != self.code or self._setup_owner(p) != owner:
            raise Check("Телефон или задание изменились при переподключении")
        if not p["online"] or now() - self.db.info["vs"] > 100:
            return False
        if queued:
            try:
                state = self.control.task(self.s)
            except phone_link.NETWORK as exc:
                if not phone_link.classify(exc)[0]:
                    raise
                return False
            if state.get("pending"):
                return False
            uncertain = state.get("expired") or state.get("uncertain")
            if not state.get("done") and not uncertain:
                raise Check(f"VSPhone не выполнил команду · {label}")
        else:
            uncertain = True
        self._setup_wait = None
        if not initial or uncertain:
            elapsed = round(time.monotonic() - start)
            result = "нет подтверждения" if uncertain else "выполнено"
            self.db.log(
                f"Телефон {p['display_number']} · VSPhone · {label} · {result} · {elapsed} с"
            )
            self.status("Сверяю экран после переподключения")
            if label == "закрытие уведомления":
                # A missing receipt is not a reason to resend the old tap.
                # Require two new matching observations after the cooldown.
                self._notice_sent = time.monotonic()
            elif self.phase == "farm_waiting":
                # Keep the original reservation. Never press Create again on
                # a stale setup frame, even when the response was lost.
                self._check_create_at = max(start + 45, time.monotonic() + 6)
                self.deadline = now() + 120
            elif self.phase == "verify_deal":
                self.deadline = now() + 45
                if uncertain:
                    self._retry_profile_later()
            elif uncertain:
                self._setup_retry_at = time.monotonic() + 6
        return True

    def _link_event(self, reason):
        p = self.db.phone(self.pid)
        if p and p["key"] == identifier(self.code):
            self.db.log(
                f"Телефон {p['display_number']} · VSPhone · {reason} · {self.phase}"
            )

    def status(self, text):
        self.db.sql(
            "UPDATE phones SET status=? WHERE id=? AND guard=0", (text, self.pid)
        )

    def profile_frame(self, im, kind):
        """Return the second frame only when both show an open lobby and profile tab."""
        if vision.tab(im) != "open" or not vision.profile_tab_visible(vision.ocr(im)):
            self.status("Не видна вкладка профиля · проверяю баланс позже")
            return None
        fresh, second, g = self.read()
        if (
            g["phase"] == "open"
            and vision.tab(second) == "open"
            and vision.profile_tab_visible(vision.ocr(second))
            and self.allowed(kind)
        ):
            return fresh
        return None

    def open_profile(self, im, kind):
        fresh = self.profile_frame(im, kind)
        if fresh is not None:
            self.status("Сверяю баланс в профиле")
            if self.phase == "return_balance":
                self.profile_sent = True
                self._profile_retry = time.monotonic() + 8
            self.act(fresh, PROFILE_TAB, kind)

    def leave_finished_table(self, frame):
        """Latch before dispatch. A stale rematch frame must never send a second Back."""
        if self.phase != "playing" or not self.saw_hand:
            return
        self.phase = "return_balance"
        self.deadline = now() + 120
        self.profile_sent = False
        if self.link.interrupted:
            self.status("После обрыва связи жду выхода со стола")
            return
        self.status("Партия завершена · выхожу со стола")
        self.act(frame, BACK, "farm")

    def finish_unplayed(self, p, g):
        """A missing deal is not a draw. Reconcile before allowing another table."""
        if p["baseline"] is None or g.get("credits") != p["baseline"]:
            raise Check("Раздачу не увидел, баланс изменился · нужна сверка")
        db = self.db
        with db.lock:
            if p["guard"] or p["oid"] or db.halt:
                raise Check("Сверка остановлена")
            running = db.config()["farm"]
            self.unplayed = (
                self.unplayed + 1 if running and not self._skipped_opponent else 0
            )
            # Only retry after two unchanged profile readings. Repeated
            # empty lobbies slow this phone down without disabling it.
            delay = min(60, 5 * 2 ** min(4, max(0, self.unplayed - 1)))
            status = "Стол закрыт до раздачи · баланс не изменился"
            if self._skipped_opponent:
                status = "Соперник пропущен · баланс не изменился"
            if running:
                status += f" · повтор через {delay} с"
            if not clear_unplayed(db.db, p, status):
                raise Check("Состояние телефона изменилось во время сверки")
            db.log(f"Телефон {p['display_number']} · {p['suffix']} · {status}")
        self.retry_after = now() + delay if running else 0
        self._create_owner = None
        self._skipped_opponent = False
        self.phase = ""
        self._check_create_at = None
        self._profile_retry = 0
        self.deadline = 0
        self.match = self.last_move = self.net = None
        self.last_move_at = 0
        self.memory = strategy.TableMemory()
        self.link = phone_link.Link(self._online, self.status, self._link_event)

    def check_exit_before_deal(self, im, g, p):
        """Do not wait for a hand on a screen that already returned to the lobby."""
        phase = g["phase"]
        if (
            self.phase == "farm_waiting"
            and self._check_create_at is not None
            and time.monotonic() < self._check_create_at
            and phase in ("open", "profile", "setup")
        ):
            # Do not release a delayed Create on a stale profile or lobby.
            return True
        if phase == "profile":
            self.finish_unplayed(p, g)
            return True
        if self.phase == "verify_deal" and not (
            0 < self._profile_retry <= time.monotonic()
            or (self.deadline and now() > self.deadline)
        ):
            return True
        kind = "farm" if p["started"] else "reconcile"
        if phase == "open":
            fresh = self.profile_frame(im, kind)
        elif phase == "setup" and (
            self.phase != "farm_waiting"
            or self._check_create_at is not None
            or now() - p["changed"] >= 45
        ):
            # A stale setup immediately after Create does not prove an exit.
            fresh, _, second = self.read()
            if second["phase"] != "setup" or not self.allowed(kind):
                return True
        else:
            return False
        if fresh is not None:
            if self.phase == "verify_deal":
                self._profile_retry = -1
            self.phase = "verify_deal"
            self.deadline = now() + 45
            self.status("Возврат до раздачи · сверяю баланс")
            self.act(fresh, PROFILE_TAB, kind)
        return True

    def select(self, f, im, kind):
        """Only deliveries may join an existing table."""
        if kind != "delivery":
            raise Check("Подключение к чужому столу доступно только для выдачи")
        db = self.db
        p = db.phone(self.pid)
        tab = "private"
        cfg = db.config()
        if now() - (p["seen"] or 0) > 90:
            raise Check("Обновите баланс перед выдачей")
        order = db.order(p["oid"])
        if not order or order["mode"] != "private":
            raise Check("Нет приватного стола покупателя")
        a = vision.rows(im, tab)
        if not list(vision.pick(a, cfg, p["balance"], set(), order)):
            self.status("Поиск приватного стола покупателя")
            return
        f, second, g = self.read()
        if g["phase"] != tab:
            return
        b = vision.rows(second, tab)
        row = vision.stable_row(a, b, cfg, p["balance"], set(), order)
        if not row:
            return
        # The OCR pass is slow. Compare the same row on a fresh third frame.
        f, third, g = self.read()
        if g["phase"] != tab or not self.allowed(kind):
            return
        y = row["y"]
        diff = ImageChops.difference(second, third).crop((10, y - 103, 1060, y + 54))
        if max(ImageStat.Stat(diff).mean) > 1.3:
            return
        with db.lock:
            latest = db.phone(self.pid)
            if (
                latest["job"] != p["job"]
                or latest["oid"] != p["oid"]
                or cfg != db.config()
                or latest["balance"] != p["balance"]
            ):
                return
            db.sql(
                "UPDATE phones SET opponent=?,stake=?,job=?,baseline=?,changed=? WHERE id=?",
                (row["name"], row["stake"], kind, p["balance"], now(), self.pid),
            )
        self.phase = "password"
        self.deadline = now() + 25
        self.status("Выбран стол · проверяю участника и ставку")
        self.act(f, (1012, y), kind)

    @staticmethod
    def stake_allowed(cfg, p, stake):
        return (
            stake in vision.STAKES
            and cfg["low"] <= stake <= cfg["high"]
            and p["balance"] is not None
            and p["balance"] - stake >= cfg["reserve"]
        )

    def farm_setup(self, im, game, p, cfg):
        """Check two fresh setups and reserve this phone before the only Create tap."""
        db = self.db
        words = vision.ocr(im)
        setup = vision.public_setup(im, game, words)
        if not setup:
            self.status(
                "Проверьте настройки · открытый стол, 36 карт, обычная скорость"
            )
            return
        stake, players = setup
        fresh, second, current = self.read()
        if current["phase"] != "setup":
            return
        words = vision.ocr(second)
        if vision.public_setup(second, current, words) != setup:
            self.status("Проверяю ставку и настройки стола")
            return
        with db.lock:
            latest = db.phone(self.pid)
            if (
                not self.allowed("farm")
                or cfg != db.config()
                or latest["job"]
                or latest["oid"]
                or latest["started"]
                or latest["stake"]
                or latest["phase"] != "setup"
                or latest["balance"] != p["balance"]
                or balance_due(latest)
                or db.waiting_for(latest)
            ):
                return
            if players != 2:
                # The default on a fresh install can be three players. A tap
                # on the selector cannot authorize a subsequent Create tap.
                prior = self.players_attempt
                if prior and time.monotonic() - prior[1] < 2.5:
                    self.status("Проверяю число игроков")
                    return
                if prior and prior[0] >= 2:
                    self.status("Выберите 2 игроков на вкладке создания")
                    return
                self.players_attempt = (prior[0] + 1 if prior else 1, time.monotonic())
                self.status(f"За столом {players} · выбираю 2 игроков")
                point = TWO_PLAYERS
            elif not self.stake_allowed(cfg, latest, stake):
                self.players_attempt = None
                target = cfg["low"]
                prior = self.slider_attempt
                attempt = prior[1] if prior and prior[0] == target else 0
                if attempt and time.monotonic() - prior[2] < 2.5:
                    self.status("Сверяю сумму после смены ставки")
                    return
                point = vision.stake_gesture(second, words, target, stake, attempt)
                if not point or attempt >= 2:
                    self.status(
                        f"В игре ставка {stake} · выставьте {target} кр. на вкладке создания"
                    )
                    return
                self.slider_attempt = (target, attempt + 1, time.monotonic())
                self.status(f"Выставляю ставку {target} кр.")
            else:
                # Reserve under the same lock as the check. Network I/O stays outside.
                other = db.lobby_owner(self.pid, stake)
                if other is not None:
                    self.status(f"Жду раздачу на телефоне {other} · {stake} кр.")
                    return
                db.dealt.pop(self.pid, None)
                # Persist the claim before dispatch. Lost acknowledgements must
                # never send Create a second time, even across a server restart.
                db.sql(
                    """UPDATE phones SET job='farm',opponent='',stake=?,baseline=balance,
                       changed=?,status=? WHERE id=?""",
                    (stake, now(), f"Создаю открытый стол · {stake} кр.", self.pid),
                )
                self.phase = "farm_waiting"
                self._create_owner = self._setup_owner(db.phone(self.pid))
                self._skipped_opponent = False
                self._check_create_at = None
                # Bound to this single Create, after two identical setup reads.
                self.created_stake = stake
                self.ready_candidate = None
                self.seat_empty = False
                self.ready_hidden = 0
                self.rival_ready = False
                self.ready_at = 0
                self.ready_retry = False
                self.deadline = now() + 120
                self.slider_attempt = None
                self.players_attempt = None
                point = CREATE_TABLE
        if self.act(fresh, point, "farm") is False and point == CREATE_TABLE:
            # Local preflight cancelled before dispatch. A lost receipt
            # must keep the original claim instead of triggering a retry.
            with db.lock:
                latest = db.phone(self.pid)
                if not self._owns_waiting_table(latest) or latest["guard"] or db.halt:
                    return
                db.sql(
                    """UPDATE phones SET job='',stake=0,baseline=NULL,status=?
                       WHERE id=? AND job='farm' AND started IS NULL AND guard=0 AND oid=''""",
                    ("Создание отменено до отправки", self.pid),
                )
                self.phase = ""
                self._create_owner = None
                self.deadline = 0
            return
        if point == CREATE_TABLE and not self._setup_wait:
            self.status(f"Свой стол · {stake} кр. · жду соперника")

    def farm_ready(self, f, im, game, p):
        """Only arm a fresh table created by this port. Never handle rematches here."""
        db = self.db
        replacement = self.phase == "await_deal"
        if (
            self.phase not in ("farm_waiting", "await_deal")
            or p["job"] != "farm"
            or bool(p["started"]) != replacement
        ):
            raise Check("Нужно сверить созданный стол")
        previous = getattr(self, "ready_candidate", None)
        self.ready_candidate = None
        if replacement and (
            self.saw_hand or self.link.interrupted or not db.config()["farm"]
        ):
            return
        phase = game["phase"]
        if phase not in ("table", "unknown"):
            return
        if phase == "table" and (
            game.get("action") not in ("ready", "wait", "unknown")
            or game.get("hand")
            or game.get("piles")
        ):
            return
        words = vision.ocr(im)
        if any(
            re.search(r"реванш|сыграть ещё|результат партии", w["s"], re.IGNORECASE)
            for w in words
        ):
            if replacement and p["started"]:
                self._begin_link_check(p, RECHECK_DEAL)
                return
            raise Check("На экране реванш · проверьте стол")
        button, active = vision.ready_button(im, words, game)
        if not button:
            if replacement:
                self.ready_hidden += 1
            self.status(
                "Свой стол · жду раздачу"
                if replacement
                else "Свой стол · жду кнопку «Готов»"
            )
            return
        amounts = vision.lobby_stakes(words)
        if amounts and amounts != {p["stake"]}:
            raise Check("Ставка созданного стола не совпала · проверьте телефон")
        # OCR often merges the top-right number with the credit icon. The
        # same table cannot change price when a player leaves. Require two
        # live, red Ready frames before using the verified creation price.
        verified_button = (
            active
            and phase == "table"
            and game.get("action") == "ready"
            and getattr(self, "created_stake", None) == p["stake"]
            and p["balance"] == p["baseline"]
        )
        if replacement and self.ready_hidden and verified_button:
            # A visitor may leave for just one captured frame. The newly
            # active button itself must still be confirmed twice below.
            self.seat_empty = True
        self.ready_hidden = 0
        name = vision.lobby_opponent(words)
        rival = vision.ready_label(words, (180, 0, 720, 600))
        if (
            not name
            and not rival
            and vision.phrase(
                words,
                r"(?:ожидание|жд[её]м)(?: игрока| соперника)?[.…]*",
                (0, 0, 1080, 750),
            )
        ):
            self.seat_empty = True
            self.status("Свой стол · жду соперника")
            return
        # A cropped nickname or a readiness badge can make the name
        # unreadable. Confirm the button and stake twice in this case.
        if (replacement or not name) and not amounts and not verified_button:
            self.status("Свой стол · сверяю ставку и готовность")
            return
        reason = "peer" if db.lobby_owner(self.pid, p["stake"]) is not None else db.exclusion(self.pid, name)
        retry = False
        if replacement and not reason:
            # A new occupant can clear our ready flag. Never toggle on
            # unchanged frames or repeat a command with an uncertain result.
            changed = name and not opponents.matches(name, p["opponent"])
            if not (changed or self.seat_empty or (rival and not self.rival_ready)):
                # The first tap can land during a seat transition. Only an
                # acknowledged gesture followed by the same, still active
                # button on two new frames permits one retry for this seat.
                if not (
                    active
                    and self.ready_at
                    and not self.ready_retry
                    and time.monotonic() - self.ready_at >= 3
                    and (verified_button or rival or name or self.rival_ready)
                ):
                    return
                retry = True
        reasons = {
            "peer": "на этой ставке ждёт свой телефон",
            "own": "свой аккаунт",
            "blocked": "соперник в исключениях",
            "unknown": "ник не читается при активном списке",
        }
        if reason and (not verified_button or self.saw_hand or self.link.interrupted):
            self.status("Сверяю стол · " + reasons[reason])
            return
        if replacement or not name or reason or opponents.clipped(name):
            # Never mix a rejected observation with a permitted one. An unreadable
            # name gets one extra chance, then leave the confirmed pre-deal lobby.
            candidate = (
                reason,
                opponents.key(name) if not reason and (not verified_button or opponents.clipped(name)) else "",
                rival if not verified_button else False,
                retry and not verified_button,
                verified_button,
            )
            stamp, receipt = time.monotonic(), f.get("frame")
            count = 1
            if (previous and previous[0] == candidate and receipt
                    and previous[1] != receipt and stamp - previous[2] <= 8):
                count += previous[3]
            if count < (3 if reason == "unknown" else 2):
                self.ready_candidate = (candidate, receipt, stamp, count)
                self.status("Сверяю стол · " + reasons[reason] if reason else
                            "Свой стол · подтверждаю активную кнопку «Готов»")
                return
        with db.lock:
            latest = db.phone(self.pid)
            if (
                latest["started"] != p["started"]
                or latest["opponent"] != p["opponent"]
                or latest["changed"] != p["changed"]
                or latest["stake"] != p["stake"]
                or latest["balance"] != p["balance"]
                or latest["baseline"] != p["baseline"]
                or not self.allowed("farm")
                or not db.config()["farm"]
            ):
                return
            current = "peer" if db.lobby_owner(self.pid, p["stake"]) is not None else db.exclusion(self.pid, name)
            if current != reason:
                return
            skip = bool(reason)
            if skip:
                self._skipped_opponent = True
                self.phase = "skip_opponent"
                self.deadline = now() + 60
                self._check_create_at = None
                db.log(f"Телефон {p['display_number']} · пропуск · {reasons[reason]}")
            elif replacement:
                db.sql("UPDATE phones SET opponent=? WHERE id=?", (name, self.pid))
                self.match = None
            else:
                db.sql(
                    "UPDATE phones SET started=?,opponent=? WHERE id=?",
                    (now(), name, self.pid),
                )
                self.phase = "await_deal"
                self.deadline = now() + 120
            self.seat_empty = False
            self.rival_ready = rival
            self.ready_retry = retry
            self.ready_at = 0
        if skip:
            self.act(f, BACK, "farm")
            return
        if self.act(f, READY, "farm") is False:
            # Only a local preflight failure returns False. An ambiguous API
            # response retains the reservation and is never sent a second time.
            with db.lock:
                latest = db.phone(self.pid)
                self._online()
                if not replacement:
                    db.sql(
                        "UPDATE phones SET started=NULL,opponent='' WHERE id=? AND started=? AND job='farm' AND guard=0",
                        (self.pid, latest["started"]),
                    )
                    self.phase = "farm_waiting"
                    self.match = None
                else:
                    self.ready_at = time.monotonic()
                self.ready_candidate = None
                self.status("Обновляю кадр перед готовностью")
            return
        if not self.link.interrupted:
            self.ready_at = time.monotonic()
        self.status(f"Свой стол · {p['stake']} кр. · ожидание раздачи")

    def _diagnose(self, method, *args):
        if not self._diagnostics:
            return
        try:
            getattr(self._diagnostics, method)(*args)
        except Exception as exc:  # noqa: BLE001 - diagnostics must never stop a live turn
            # A full disk or unavailable folder must never stop the game.
            if not self._diagnostic_error:
                self._diagnostic_error = True
                try:
                    self.db.log(
                        "Не удалось записать диагностику паузы · " + type(exc).__name__
                    )
                except sqlite3.Error:
                    self._diagnostics = None

    def _check_stalled_defence(self, g):
        # The local rescans run only for an active farm after CAPTURE_SECONDS.
        # Let both OCR and hand memory recover a cover before conceding.
        if (
            not g.get("fallback_take")
            or g.get("action") != "take"
            or not g.get("uncertain")
            or g.get("moves")
            or g.get("cover_only")
            or not self._read_stall
            or self.link.interrupted
            or self.memory.own.pending
        ):
            self._take_candidate = None
            return
        key = (
            self._read_stall[0],
            self.link.epoch,
            vision.defence_key(g),
            tuple(g["hand"]),
            g.get("stock_empty"),
        )
        stamp = time.monotonic()
        if not self._take_candidate or self._take_candidate[0] != key:
            self._take_candidate = (key, stamp)
        elif stamp - self._take_candidate[1] >= TAKE_RECHECK_SECONDS:
            g["take_only"] = g["fallback_take"]
            g["report"] = table_view.report(g)

    def _clear_stall(self, reason):
        self._read_stall = None
        self._take_candidate = None
        self._diagnose("finish", reason)

    def _blocked(self, g, p, im, reason=None):
        if g.get("phase") == "table" and g.get("action") == "wait":
            self._waiting_for_read(g, p)
            return
        if (
            p["job"] != "farm"
            or g.get("phase") != "table"
            or g.get("action") == "ready"
        ):
            self._clear_stall("turn_changed")
            return
        if reason:
            g = {**g, "issue": reason}
        self._waiting_for_read(g, p)
        if self._read_stall and self._diagnostics:
            self._diagnose(
                "blocked",
                p,
                g,
                im,
                self._read_stall[1],
                time.monotonic(),
                reason or g.get("issue", "uncertain"),
            )

    def _waiting_for_read(self, g, p):
        """Record one diagnostic per blocked turn, never profile pixels or names."""
        message = table_view.read_status(g)
        if g.get("action") == "wait" or p["job"] != "farm":
            self._clear_stall("wait")
            self.status(message)
            return
        stamp = time.monotonic()
        key = p["started"]
        stall = self._read_stall
        if not stall or stall[0] != key:
            if stall:
                self._clear_stall("new_game")
            self._read_stall = (key, stamp, False)
        elif stamp - stall[1] >= READ_WARNING_SECONDS:
            seconds = int(stamp - stall[1])
            if not stall[2]:
                self.db.log(
                    f"Телефон {p['display_number']} · пауза {seconds} с · {message} · "
                    f"{table_view.stall_note(g)}"
                )
                self._read_stall = (key, stall[1], True)
            message += f" · {seconds} с"
        self.status(message)

    def play(self, f, im, g, p):
        kind = p["job"]
        if not p["started"]:
            raise Check("Нет подтверждённого начала партии")
        if g.get("uncertain") and not (
            kind == "farm"
            and (
                g.get("cover_only")
                or (g.get("action") == "take" and g.get("take_only"))
                or (g.get("action") == "lead" and g.get("lead_cards"))
                or (g.get("action") == "pass" and g.get("pass_only"))
                or (g.get("action") == "done" and g.get("done_only"))
                or (g.get("action") in vision.THROW_ACTIONS and g.get("throw_suits"))
            )
        ):
            if (
                kind == "farm"
                and g.get("action") == "lead"
                and not g.get("piles")
                and not g.get("lead_check")
            ):
                card = table_view.first_visible_card(im)
                if card and self.last_move != ("first", card):
                    fresh, second, current = self.read()
                    if (
                        current.get("phase") == "table"
                        and current.get("action") == "lead"
                        and not current.get("uncertain", True)
                        and not current.get("piles")
                    ):
                        # The opening animation ended. Plan from the clear hand
                        # and require a second clear capture before any swipe.
                        return self._play_turn(current, p, second)
                    if (
                        current["phase"] == "table"
                        and current.get("action") == "lead"
                        and not current.get("piles")
                        and not current.get("lead_check")
                        and table_view.first_visible_card(second) == card
                    ):
                        self.last_move = ("first", card)
                        self.last_move_at = now()
                        self._clear_stall("edge_lead")
                        self.status("Первый ход по видимому краю карты")
                        self.act(fresh, (*card, 540, 940), kind)
                        return
            if kind != "farm":
                self._waiting_for_read(g, p)
            else:
                self._blocked(g, p, im)
            return
        if kind == "delivery":
            words = vision.ocr(im)
            surrender = vision.phrase(words, "Сдаться")
            if surrender and self.phase == "playing":
                self.phase = "confirm_leave"
                self.act(f, surrender, kind)
                return
            if self.phase == "playing":
                raise Check("Кнопка завершения не распознана")
            return
        return self._play_turn(g, p, im)

    def _play_turn(self, g, p, im=None):
        kind = p["job"]
        action = vision.turn(g)
        if not action:
            if g.get("uncertain") and not g.get("check_trump"):
                self._blocked(g, p, im)
                return
            if (
                self._diagnostics
                and not g.get("check_trump")
                and g.get("action") in ("take", "lead", "done", "pass")
            ):
                self._blocked(g, p, im, "no_safe_move")
                return
            self._clear_stall("wait_or_recheck")
            if (
                g.get("action") == "wait"
                and self.last_move
                and self.last_move[0] != "throw"
                and not g.get("piles")
                and not g.get("uncertain", True)
            ):
                self.last_move = None
            self.status(
                "Перепроверяю руку перед козырем"
                if g.get("check_trump")
                else "Ждём хода"
            )
            return
        throwing = g["action"] in vision.THROW_ACTIONS
        if throwing:
            key = vision.throw_key(g)
        elif g["action"] == "take":
            key = vision.defence_key(g)
        else:
            key = ("lead", tuple(g["hand"]), g.get("trump"))
        if self.last_move == key and not (g.get("replan") or g.get("settled_turn")):
            # Never repeat a tap or an unverified drag. Keep observing until
            # the position changes or the turn tracker allows a new decision.
            if self._diagnostics and now() - self.last_move_at >= 2:
                self._blocked(g, p, im, "unchanged_after_move")
            if now() - self.last_move_at > 10:
                self.status("Стол не изменился · жду смены позиции")
            return
        f, fresh_image, fresh = self.read()
        if throwing:
            action = vision.confirm_throw(g, action, fresh)
        elif g["action"] == "take":
            if g.get("settled_turn") and g.get("failed_covers"):
                self.link.prepare_cover(fresh)
            action = vision.confirm_defence(g, action, fresh)
        elif g.get("action") == "lead":
            action = vision.confirm_lead(g, action, fresh)
            if not action:
                if self._diagnostics:
                    self._blocked(fresh, p, fresh_image, "lead_changed")
                self.status("Сверяю первый ход на новом кадре")
                return
        elif fresh != g:
            return
        if not action:
            if fresh.get("phase") == "table" and fresh.get("uncertain"):
                self._blocked(fresh, p, fresh_image)
            else:
                if self._diagnostics:
                    self._blocked(fresh, p, fresh_image, "confirmation_changed")
                else:
                    self._clear_stall("confirmation_changed")
                self.status("Сверяю изменение стола")
            return
        self._clear_stall("move_confirmed")
        self.last_move = key
        self.last_move_at = now()
        if g.get("replan"):
            self.status("Карта осталась в руке · выбираю новый ход")
        elif throwing and len(action) == 4:
            self.status("Партия · Подкидываю карту")
        elif throwing and g.get("pass_only"):
            self.status("Партия · Пас · рука сверена после хода")
        elif throwing and g.get("done_only"):
            self.status("Партия · Бито · все пары подтверждены")
        elif throwing and (g.get("suspect_cover") or fresh.get("suspect_cover")):
            self.status(
                "Партия · "
                + table_view.ACTIONS[g["action"]]
                + " · масть сверена по правилам"
            )
        elif g["action"] == "lead" and g.get("uncertain") and g.get("lead_cards"):
            self.saw_hand = True
            self.status("Первый ход по подтверждённой карте")
        elif g["action"] == "take" and (g.get("cover_only") or fresh.get("cover_only")):
            self.saw_hand = True
            self.status(
                "Защита видимой картой · " + table_view.cover_label(fresh, action)
            )
        elif g["action"] == "take" and len(action) == 4:
            self.status("Отбиваюсь · " + table_view.cover_label(fresh, action))
        elif g.get("take_only"):
            self.status("Беру · после перепроверки руки не удалось подтвердить защиту")
        else:
            self.status("Партия · " + g["report"].splitlines()[0])
        self.act(f, action, kind)

    def invite(self, f, im, g, p, order):
        kind = "delivery"
        step = self.phase
        if not step and g["phase"] == "profile" and "credits" in g:
            if (
                g["credits"]
                < order["amount"] - order["verified"] + self.db.config()["reserve"]
            ):
                raise Check("Недостаточно кредитов")
            self.phase = "friends"
            self.deadline = now() + 120
            self.act(f, (264, 1114), kind)
            return
        words = vision.ocr(im)

        def find(rx):
            return vision.phrase(words, rx)

        if step == "friends":
            who = find(re.escape(order["nick"]))
            if not who:
                return
            options = [w for w in words if abs(w["y"] + w["h"] // 2 - who[1]) < 62]
            target = vision.phrase(options, "Принять|Пригласить")
            if not target:
                return
            self.phase = "return"
            self.act(f, target, kind)
        elif step == "return" and find("Друзья"):
            self.phase = "create"
            self.act(f, (938, 2090), kind)
        elif step == "create" and g["phase"] == "setup":
            # Never drag a monetary slider based on an estimated position.
            import game_view

            if game_view._counter(im, 212) != order["stake"]:
                stake = vision.text_at(words, 655, 124, 290, 151)
                if vision.cash(stake) != order["stake"]:
                    raise Check("Установите нужную ставку в настройках стола")

            def bright(x, y):
                return (
                    min(ImageStat.Stat(im.crop((x - 30, y - 25, x + 30, y + 25))).mean)
                    > 211
                )

            if not bright(112, 741):
                self.act(f, (139, 739), kind)
                return
            if not bright(283, 992):
                self.act(f, (320, 994), kind)
                return
            if not find("Приватная"):
                raise Check("Проверьте приватность стола")
            tick = im.crop((119, 1764, 171, 1814)).convert("RGB")
            if max(ImageStat.Stat(tick).mean) < 172:
                self.phase = "privacy"
                self.act(f, (144, 1791), kind)
                return
            self.phase = "privacy"
        elif step == "privacy" and g["phase"] == "setup":
            if not find("Приватная") or not vision.phrase(
                words, "Создать", (565, 1700, 480, 210)
            ):
                raise Check("Не подтверждён приватный стол")
            if vision.cash(vision.text_at(words, 655, 124, 290, 151)) != order["stake"]:
                raise Check("Ставка не подтверждена")
            tick = im.crop((119, 1764, 171, 1814))
            if max(ImageStat.Stat(tick).mean) < 172:
                raise Check("Не подтверждена приватность")
            self.phase = "invite"
            self.act(f, (822, 1800), kind)
        elif step == "invite" and find("Пригласить"):
            self.phase = "recipient"
            self.act(f, find("Пригласить"), kind)
        elif step == "recipient":
            who = find(re.escape(order["nick"]))
            if not who:
                return
            self.phase = "waiting"
            self.deadline = now() + 65
            self.act(f, who, kind)

    def _begin_link_check(self, p, reason=RECHECK_LINK):
        """Keep the original reservation until the profile proves the outcome.

        No Ready, Back or Create is permitted here. A 'ready' screen can be
        the rematch, and the same stake may still be awaiting settlement.
        """
        owner = self.db.reset_identity(p)
        if self.phase == "link_check":
            if self._link_owner != owner:
                raise Check("Задание изменилось при сверке")
            self.deadline = 0
            return
        self._clear_stall("reconcile")
        self.phase = "link_check"
        self._link_owner = owner
        self._check_reason = reason
        self._notice = self.ready_candidate = None
        self._check_balance = None
        self.profile_sent = False
        self._profile_retry = 0
        self.deadline = 0
        self.status(reason)
        self.db.log(f"Телефон {p['display_number']} · {reason} · старт {p['started']}")

    def resume_old_link(self):
        """One-time recovery for the old generic error after the owner enables farm."""
        db = self.db
        with db.lock:
            p = db.phone(self.pid)
            if (
                not link_claim(p) or not db.config()["farm"] or db.halt
                or (self.stop and self.stop.is_set()) or db.info.get("vs_error")
                or db.refs.get(self.pid) != self.code or p["key"] != identifier(self.code)
                or "task" in self.s or self._setup_wait or not db.reset_token(p)
            ):
                return
            reason = RECHECK_LINK if p["status"] in (LINK_STOP, RECHECK_LINK) else RECHECK_DEAL
            db.sql("UPDATE phones SET guard=0,status=? WHERE id=?", (reason, self.pid))
            self._begin_link_check(p, reason)

    def _check_link_result(self, im, g, p):
        db = self.db
        if db.reset_identity(p) != self._link_owner:
            raise Check("Задание изменилось при сверке")
        if (
            self._setup_wait or self._recovery is not None or "task" in self.s
            or (self.stop and self.stop.is_set()) or not self.allowed("farm")
            or db.info.get("vs_error")
        ):
            return
        phase = g["phase"]
        if phase != "profile":
            self._check_balance = None
        if phase in ("open", "setup") and time.monotonic() >= self._profile_retry:
            if phase == "open":
                fresh = self.profile_frame(im, "farm")
            else:
                fresh, _, second = self.read()
                if second["phase"] != "setup":
                    return
            if fresh and db.reset_identity(db.phone(self.pid)) == self._link_owner:
                self._profile_retry = time.monotonic() + 8
                self.act(fresh, PROFILE_TAB, "farm")
            return
        if phase != "profile" or _counters(g) is None:
            return

        # read() already required two equal profile frames. If the balance
        # can still be settling, poll it again before archiving an ambiguity.
        if g["credits"] != p["balance"] or p["baseline"] is None:
            return
        delta = g["credits"] - p["baseline"]
        if abs(delta) > p["stake"]:
            if self._check_balance is None or self._check_balance[0] != delta:
                self._check_balance = (delta, time.monotonic())
                self.status("Изменение больше ставки · перепроверяю баланс")
            elif time.monotonic() - self._check_balance[1] >= 15:
                raise Check("Изменение баланса превышает ставку · проверьте профиль")
            return
        if not farm_payout(delta, p["stake"]):
            if self._check_balance is None or self._check_balance[0] != delta:
                self._check_balance = (delta, time.monotonic())
            if time.monotonic() - self._check_balance[1] < 5:
                return

        if not db.reconcile_link(self.pid, self._link_owner, self._check_reason):
            raise Check("Изменились условия сверки · проверьте профиль")
        self._profile_retry = self.deadline = self.retry_after = self.unplayed = 0
        self.phase = ""
        self._link_owner = self._create_owner = self.net = self.match = self.last_move = None
        self._check_create_at = self._notice_owner = self._check_balance = None
        self.last_move_at = 0
        self._skipped_opponent = self.saw_hand = self.profile_sent = False
        self.link = phone_link.Link(self._online, self.status, self._link_event)
        self.memory = strategy.TableMemory()

    def _read_tick(self):
        # Retry only the observation stage. Stale move/creation attempts must
        # never be replayed as a side effect of retrying an entire tick.
        try:
            result = self.read()
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            p = self.db.phone(self.pid)
            if (
                isinstance(exc, phone_link.NETWORK)
                or not p or p["oid"] or p["job"] not in ("farm", "")
                or p["guard"] or not p["enabled"] or self.db.halt
                or not (self._recovery is not None or self.link.interrupted
                        or self.db.info.get("vs_error") or self._broken_reads)
                or self._broken_reads >= 3
            ):
                raise
            self._broken_reads += 1
            self._link_event(f"повтор чтения {self._broken_reads} · {error_tag(exc)}")
            self._notice = None
            self.s.pop("frame", None)
            self.s.pop("preview", None)
            self.control.preview.close()
            self.db.refresh.set()
            if p["started"]:
                self._recover_connection()
            self._setup_retry_at = time.monotonic() + self._broken_reads
            return None
        self._broken_reads = 0
        return result

    def _retry_profile_later(self):
        # Only the profile tab is idempotent on a verified open lobby.
        if not self._profile_retry:
            self._profile_retry = time.monotonic() + 6

    def _recover_connection(self):
        self._notice = None
        self._online()  # checks owner, cancellation, match identity and deadline
        if self._recovery is not None:
            return
        waiting = self._observation is not None
        self.link.lost(quiet=waiting)
        self.s.pop("frame", None)
        p = self.db.phone(self.pid)
        self._recovery = time.monotonic()
        self._task_result = ""
        if waiting:
            reason = "Жду подтверждения · " + self._pending_status(
                self._observation.stage
            )
        else:
            self.s.pop("preview", None)
            self.control.preview.close()
            self.db.refresh.set()
            reason = "Переподключение · " + (
                "нет ответа о команде" if "task" in self.s else "нет свежего кадра"
            )
        self.status(reason)
        self.db.log(
            f"Телефон {p['display_number']} · VSPhone · {reason} · {self.phase}"
        )

    @staticmethod
    def _pending_status(stage):
        return {
            "queued": "в очереди",
            "running": "выполняется",
            "missing": "нет записи о команде",
            "partial": "неполный ответ",
        }.get(stage, "статус неизвестен")

    def _resume_connection(self):
        # A late task response need not block an independently verified effect.
        if "task" in self.s:
            task = self.s["task"]
            state = self.link.read(
                lambda: self.control.task(self.s), source="статус команды"
            )
            if state.get("pending"):
                stage = state.get("stage", "unknown")
                self.status("Сверяю команду VSPhone · " + self._pending_status(stage))
                if self._observation is None or len(task[0]) != 1:
                    return False
                frame, _, game = self.capture()
                if not self._online() or self.s.get("task") is not task:
                    self._observation.first = None
                    return False
                self._observation.frames += 1
                if self._observation.first_delay is None:
                    self._observation.first_delay = round(
                        time.monotonic() - self._recovery, 1
                    )
                if self._observation.confirmed(
                    stage, frame.get("frame"), game, self.link.epoch
                ):
                    # The next decision starts with another independent read.
                    # Never replay the original touch or act on a proof frame.
                    del self.s["task"]
                    self._task_result = "эффект подтверждён двумя кадрами"
                    return True
                return False
            uncertain = state.get("uncertain") or state.get("expired")
            rejected_drag = (
                state.get("rejected") is True
                and self._observation is not None
                and self._observation.kind == "drag"
            )
            if not state.get("done") and not uncertain and not rejected_drag:
                raise Check("VSPhone не выполнил команду · проверьте стол")
            if self.phase == "playing" and not uncertain:
                self.link.completed()
            self._task_result = (
                "срок подтверждения истёк" if uncertain else "команда подтверждена API"
            )
            if rejected_drag:
                self._task_result = "перетаскивание отклонено · сверяю стол"
            if uncertain and self.phase == "return_balance" and self.profile_sent:
                self._retry_profile_later()
        return True

    def tick(self):
        try:
            if self._setup_wait and not self._poll_setup():
                return
            if time.monotonic() < self._setup_retry_at:
                return
            if self._recovery is not None and not self._resume_connection():
                return
            current = self._read_tick()
            if current is None:
                return
            f, im, g = current
            if self._recovery is not None:
                self._online()
                p = self.db.phone(self.pid)
                elapsed = round(time.monotonic() - self._recovery)
                result = self._task_result or "кадр получен"
                if self._observation and self._observation.frames:
                    result += (
                        f" · кадров {self._observation.frames} · первый через "
                        f"{self._observation.first_delay} с · {self._pending_status(self._observation.stage)}"
                    )
                self.db.log(
                    f"Телефон {p['display_number']} · VSPhone · {result} · {elapsed} с · {g['phase']}"
                )
                self._recovery = None
                self._observation = None
                self.status("Сверяю экран VSPhone")
            self._tick(f, im, g)
        except ValueError as exc:
            # The Windows OCR worker resets its pipe before raising this error.
            # A prompt or lobby scan can be repeated, not the last gesture.
            p = self.db.phone(self.pid)
            if (str(exc) != "Недоступен Windows OCR" or not p or p["oid"]
                    or p["job"] not in ("", "farm") or p["guard"]):
                raise
            self._notice = self.ready_candidate = None
            self._setup_retry_at = time.monotonic() + 2
            self.status("Повторяю чтение экрана")
            if time.monotonic() >= self._preview_log_at:
                self._preview_log_at = time.monotonic() + 30
                self._link_event("повтор OCR · " + error_tag(exc))
        except PreviewUnavailable:
            # Only a pre-deal read failed. Start with a new frame next tick.
            return
        except phone_link.RetryLater:
            self._recover_connection()

    def _waiting_tick(self, f, im, g, p):
        """A soft pause blocks new deals, not reconciliation of a creation."""
        if (
            self.db.halt
            or p["guard"]
            or not p["enabled"]
            or (self.stop and self.stop.is_set())
        ):
            return
        if not p["online"] or self.db.info.get("vs_error") or now() - self.db.info["vs"] > 100:
            self.ready_candidate = None
            self.status("Жду обновления статуса VSPhone")
            return
        if not self._owns_waiting_table(p) or self.db.refs.get(self.pid) != self.code:
            raise Check("При ожидании раздачи изменилось задание телефона")
        if self._setup_wait:
            return
        if p["balance"] != p["baseline"]:
            raise Check("Раздачу не увидел, баланс изменился · нужна сверка")
        if g["phase"] == "unconfirmed" or (
            g["phase"] == "profile" and _counters(g) is None
        ):
            self.status("Баланс не подтверждён · проверяю ещё раз")
            return
        if self.check_exit_before_deal(im, g, p):
            self.ready_candidate = None
            return
        if self.phase != "farm_waiting":
            return
        if self.deadline and now() > self.deadline:
            message = "Время ожидания вышло · жду возврата в профиль"
        elif not self.db.config()["farm"]:
            message = "Фарм на паузе · жду закрытия стола"
        elif not self.allowed("farm"):
            message = "Ставка или резерв изменились · жду закрытия стола"
        else:
            self.farm_ready(f, im, g, p)
            return
        self.ready_candidate = None
        if p["status"] != message:
            self.status(message)
            self.db.log(f"Телефон {p['display_number']} · {message}")

    def _closed_notice(self, f, im, g, p):
        """Dismiss one specific modal. Never use a saved coordinate as a command."""
        candidate, self._notice = self._notice, None
        if (
            p["job"] not in ("", "farm") or p["oid"]
            or g.get("phase") not in ("unknown", "open")
            or g.get("hand") or g.get("piles") or not farm_dialog.possible(im)
        ):
            return False
        # The modal obscures the controls behind it even if OCR fails.
        self.ready_candidate = None
        if self._notice_sent and time.monotonic() - self._notice_sent < 8:
            return True
        if not self.db.config()["farm"]:
            return True
        point = farm_dialog.closed_table_ok(im, vision.ocr)
        if not point or not f.get("frame"):
            self.status("Сверяю сообщение на экране")
            return True
        owner = self._setup_owner(p)
        if (
            not candidate or candidate[0] != owner or candidate[1] == f["frame"]
            or time.monotonic() - candidate[2] > 6
            or max(abs(a - b) for a, b in zip(point, candidate[3])) > 18
        ):
            self._notice = (owner, f["frame"], time.monotonic(), point)
            self.status("Игра закрыта · проверяю кнопку ОК")
            return True
        db = self.db
        with db.lock:
            current = db.phone(self.pid)
            if (
                not current or self._setup_owner(current) != owner
                or db.halt or (self.stop and self.stop.is_set()) or current["guard"]
                or not current["enabled"] or not current["online"]
                or not db.config()["farm"] or db.info.get("vs_error")
                or now() - db.info["vs"] > 100 or db.refs.get(self.pid) != self.code
                or current["key"] != identifier(self.code)
                or self._setup_wait or "task" in self.s or self._recovery is not None
                or time.monotonic() - self.last > 6
                or time.monotonic() - self.control.last_action < 2.22
            ):
                return True
            self._notice_sent = time.monotonic()
            self._notice_owner = owner
            self.status("Игра закрыта · нажимаю ОК и сверяю профиль")
        self._send_setup(
            {"frame": f["frame"], "confirm": True, "action": "tap",
             "x": point[0], "y": point[1]},
            point, label="закрытие уведомления",
        )
        self._link_event("окно закрытой игры · ОК отправлено · жду новый экран")
        # No settlement on a dialog. The normal lobby/profile path verifies
        # the balance, records a dealt game or releases an unplayed table.
        self.deadline = now() + 120 if p["job"] else 0
        self.profile_sent = False
        self._profile_retry = time.monotonic() if self.phase == "verify_deal" else 0
        return True

    def _tick(self, f, im, g):
        db = self.db
        p = db.phone(self.pid)
        cfg = db.config()
        kind = p["job"] or "farm"
        phase = g["phase"]
        if self._closed_notice(f, im, g, p):
            return
        # A readable hand is evidence for choosing a card, not a prerequisite
        # for checking a finished stake. This branch is farm-only and never
        # grants permission to start another game before reconciliation.
        if self.phase == "link_check":
            self._check_link_result(im, g, p)
            return
        if (
            p["job"] == "farm" and p["started"] and not p["oid"]
            and self.allowed("farm") and self.phase in (
                "playing", "await_deal", "verify_deal", "return_balance", "skip_opponent"
            )
        ):
            expired = self.deadline and now() > self.deadline
            unread = self.phase == "playing" and not self.saw_hand
            if expired or (unread and phase in ("open", "setup", "profile")):
                self._begin_link_check(p, RECHECK_TIMEOUT if expired else RECHECK_DEAL)
                # Re-enter the profile reader for a verified pair after a direct jump.
                if phase != "profile":
                    self._check_link_result(im, g, p)
                return
            if phase == "profile" and _counters(g) is not None:
                delta = g["credits"] - p["baseline"]
                if not self._skipped_opponent and (
                    (not self.saw_hand and delta)
                    or (self.saw_hand and not farm_payout(delta, p["stake"]))
                ):
                    interrupted = self.link.interrupted or self._notice_owner == self._setup_owner(p)
                    self._begin_link_check(p, RECHECK_LINK if interrupted else RECHECK_DEAL)
                    return
        # Farm always starts from a verified balance. Even a fresh public
        # lobby is only a way back to the profile, never a source of games.
        if phase in ("open", "setup") and not p["job"] and self.allowed("balance"):
            if phase == "open":
                self.open_profile(im, "balance")
                return
            if phase == "setup" and (balance_due(p) or db.waiting_for(p)):
                fresh, _, current = self.read()
                if current["phase"] == "setup" and self.allowed("balance"):
                    self.status("Сверяю баланс в профиле")
                    self.act(fresh, PROFILE_TAB, "balance")
                return
        if self.phase == "farm_waiting" or (
            self.phase in ("verify_deal", "skip_opponent") and not p["started"]
        ):
            self._waiting_tick(f, im, g, p)
            return
        if not p["job"] and (p["oid"] or p["started"] or p["stake"]):
            self.status("Проверьте незавершённое задание")
            return
        if not self.allowed(kind):
            if (
                kind == "farm"
                and p["job"] == "farm"
                and p["started"]
                and not db.halt
                and p["enabled"]
                and not p["guard"]
                and not p["oid"]
                and p["balance"] is not None
                and self.phase
                in ("playing", "await_deal", "return_balance", "verify_deal")
            ):
                # Inventory can expire between capture and this permission
                # check. Discard the frame. A soft pause only forbids new deals.
                self._wait_inventory()
                return
            if p["job"] and (
                db.halt
                or kind == "farm"
                and not cfg["farm"]
                and not p["started"]
                or kind == "delivery"
                and not cfg["delivery"]
            ):
                raise Check("Автоматизация остановлена. Сверьте состояние")
            if not p["job"] and cfg["farm"] and p["balance"] is None:
                self.status("Откройте игровой профиль для чтения баланса")
            return
        if self.deadline and now() > self.deadline:
            raise Check("Истекло время ожидания. Проверьте стол")
        if phase == "unconfirmed" or (phase == "profile" and _counters(g) is None):
            self.status("Баланс не подтверждён · проверяю ещё раз")
            return
        if (
            kind == "farm"
            and p["job"] == "farm"
            and not self.saw_hand
            and self.phase in ("await_deal", "playing", "verify_deal", "skip_opponent")
            and self.check_exit_before_deal(im, g, p)
        ):
            return
        if self.phase == "skip_opponent":
            if p["started"] and phase == "table" and g.get("hand"):
                # The previous Ready may have raced a seat change.
                self._skipped_opponent = False
                self.phase = "await_deal"
            else:
                return
        if (
            self.phase == "await_deal"
            and kind == "farm"
            and getattr(self, "ready_at", 0)
            and im is not None
            and not self.saw_hand
            and (
                phase == "unknown"
                or (
                    phase == "table"
                    and g.get("action") in ("ready", "wait", "unknown")
                    and not g.get("hand")
                    and not g.get("piles")
                )
            )
        ):
            self.farm_ready(f, im, g, p)
            return
        if p["started"]:
            if phase == "profile":
                diff = g["credits"] - p["baseline"]
                if (
                    kind == "farm"
                    and self.saw_hand
                    and self.phase == "playing"
                    and diff
                ):
                    self.phase = "return_balance"
                if (
                    self.phase != "return_balance"
                    or not -p["stake"] <= diff <= p["stake"]
                ):
                    raise Check("Неясный результат партии")
                db.record(self.pid, diff, self.net)
                self._profile_retry = 0
                self.unplayed = self.retry_after = 0
                self.net = None
                self.phase = ""
                self.last_move = None
                self.saw_hand = False
                self.match = None
                self.link = phone_link.Link(self._online, self.status, self._link_event)
                self.deadline = 0
                return
            if self.phase == "await_deal" and phase == "table":
                if g["action"] == "ready" or (
                    g["action"] == "wait" and g.get("hand") == [] and kind == "farm"
                ):
                    return
                self.phase = "playing"
                self.deadline = now() + 900
                self.saw_hand = False
                self.profile_sent = False
                self.memory = strategy.TableMemory()
                self.memory.observe(g, epoch=self.link.epoch)
                if kind == "farm" and self._diagnostics:
                    self._diagnose(
                        "observe", g, self.memory, self.link.epoch, p["started"], im
                    )
            if phase == "table" and g["action"] != "ready" and self.phase == "playing":
                if g.get("hand") and not g.get("uncertain", True):
                    if kind == "farm" and not self.saw_hand:
                        with db.lock:
                            db.dealt[self.pid] = db.reset_identity(p)
                    self.saw_hand = True
                if kind == "farm" and not self.link.can_play(g, receipt=f.get("frame")):
                    if self._diagnostics:
                        self._blocked(g, p, im, "connection_check")
                    return
                if kind == "farm" and self.memory.own.waiting:
                    if self._diagnostics and now() - self.last_move_at >= 4:
                        self._blocked(g, p, im, "unchanged_after_move")
                    self.status("Сверяю стол после хода")
                    return
                self.play(f, im, g, p)
                return
            if kind == "farm" and self.phase == "playing" and vision.finished_table(g):
                if self.saw_hand:
                    self.leave_finished_table(f)
                else:
                    self._begin_link_check(p, RECHECK_DEAL)
                return
            if (
                kind == "farm"
                and self.phase in ("playing", "return_balance")
                and phase in ("open", "setup")
            ):
                if self.phase == "playing":
                    self.phase = "return_balance"
                    self.deadline = now() + 120
                    self.status("Партия завершена · сверяю баланс")
                if self.profile_sent and time.monotonic() < self._profile_retry:
                    return
                if phase == "open":
                    self.open_profile(im, "farm")
                elif phase == "setup":
                    fresh, _, second = self.read()
                    if second["phase"] == "setup" and self.allowed("farm"):
                        self.profile_sent = True
                        self._profile_retry = time.monotonic() + 8
                        self.act(fresh, PROFILE_TAB, "farm")
                return
            if kind == "farm" and (self.phase == "return_balance" or phase == "table"):
                return
            words = vision.ocr(im)
            if kind == "farm":
                if vision.finished_table(g, words):
                    if self.saw_hand:
                        self.leave_finished_table(f)
                    else:
                        self._begin_link_check(p, RECHECK_DEAL)
                return
            text = " ".join(w["s"] for w in words).casefold()
            if (
                kind == "delivery"
                and self.phase == "confirm_leave"
                and "сдаться" in text
            ):
                ok = vision.phrase(words, "Да|Сдаться", (100, 900, 930, 550))
                if ok:
                    self.phase = "settling"
                    self.act(f, ok, kind)
                return
            if re.search(
                r"побед|выиграл|проиграл|ничья|поражени|партия завершена", text
            ):
                if kind == "delivery":
                    self.net = vision.net_winnings(words, p["opponent"])
                exit_button = vision.phrase(words, "Выйти|Закрыть|Профиль|Меню")
                if exit_button:
                    self.phase = "return_balance"
                    self.act(f, exit_button, kind)
                    return
            if (
                kind == "delivery"
                and self.phase == "return_balance"
                and phase in ("open", "private", "setup")
            ):
                self.act(f, (136, 2090), kind)
                return
            if phase == "table" and g["action"] == "ready":
                raise Check("Проверьте итог партии")
            return
        if kind == "farm" and p["job"]:
            raise Check("Нет подтверждения создания стола · сверьте телефон")
        if self.phase == "waiting":
            words = vision.ocr(im)
            pt = vision.ready(words, p)
            if pt and p["balance"] - p["stake"] >= cfg["reserve"]:
                self.phase = "await_deal"
                self.deadline = now() + 90
                db.sql(
                    "UPDATE phones SET started=?,baseline=balance WHERE id=?",
                    (now(), self.pid),
                )
                self.act(f, pt, kind)
                self.status("Ожидание раздачи")
            return
        if kind == "delivery":
            o = db.order(p["oid"])
            if o["mode"] == "invite":
                if not self.deadline:
                    self.deadline = now() + 120
                self.invite(f, im, g, p, o)
                return
            if self.phase == "password":
                words = vision.ocr(im)
                if not vision.phrase(words, "пароль|код"):
                    return
                pin = db.pins.pop(p["oid"], None)
                if not pin:
                    raise Check("Нет кода комнаты")
                self.phase = "enter"
                self.act(f, pin, kind)
                return
            if self.phase == "enter":
                words = vision.ocr(im)
                ok = vision.phrase(words, "Войти|ОК|OK|Присоединиться")
                if not ok:
                    return
                self.phase = "waiting"
                self.act(f, ok, kind)
                return
        if p["balance"] - cfg["reserve"] < (
            cfg["low"] if kind == "farm" else p["stake"]
        ):
            self.status("Остановка по балансу")
            return
        if kind == "farm":
            if db.waiting_for(p):
                db.allocate()
                return
            if now() < self.retry_after:
                return
            if phase == "profile":
                self.slider_attempt = None
                self.players_attempt = None
                self.status("Открываю настройки своего стола")
                self.act(f, SETUP_TAB, "farm")
            elif phase == "setup":
                if cfg["low"] == cfg["high"]:
                    other = db.lobby_owner(self.pid, cfg["low"])
                    if other is not None:
                        self.status(f"Жду раздачу на телефоне {other} · {cfg['low']} кр.")
                        return
                self.farm_setup(im, g, p, cfg)
            else:
                self.status("Откройте вкладку «Профиль»")
        elif phase == "private":
            self.select(f, im, kind)
        elif phase == "profile" and "credits" in g:
            self.act(f, (674, 2094), kind)
        else:
            self.status("Откройте вкладку «Профиль»")


def inspect_phone(db, pid):
    port = db.ports.get(pid)
    if not port or db.refs.get(pid) != port.code:
        raise Check("Нет связи")
    if not port.lock.acquire(blocking=False):
        stamp, msg = db.views.get(pid, (0, ""))
        return msg if now() - stamp < 6 else "Телефон занят. Повторите проверку позже."
    try:
        if db.phone(pid).get("job") == "onboard":
            return "Идёт настройка Google Play. Откройте карточку телефона."
        port.read()
        return db.views[pid][1]
    finally:
        port.lock.release()


def monitor(db, stop, pid, code):
    # Release the slot even if an inventory refresh races construction
    # or the preview channel raises on shutdown.
    port = None
    try:
        with db.lock:
            if db.refs.get(pid) != code or not db.phone(pid):
                return
            port = Port(db, pid, code)
            port.stop = stop
            db.ports[pid] = port
            db.sql(
                "UPDATE phones SET status='' WHERE id=? AND status='Повторяю запуск наблюдения'",
                (pid,),
            )
        _poll_phone(db, stop, pid, code, port)
    finally:
        if port is not None and getattr(port, "_diagnostics", None):
            port._clear_stall("monitor_stopped")
        with db.lock:
            db.ports.pop(pid, None)
            db.active.discard(pid)


def _poll_phone(db, stop, pid, code, port):
    last_idle = 0
    try:
        while not stop.is_set() and db.refs.get(pid) == code:
            p = db.phone(pid)
            if not p:
                break
            if p["job"] == "onboard":
                with port.lock:
                    phone_setup.tick(port)
                stop.wait(2.4)
                continue
            if (
                not p["enabled"]
                and not p["job"]
                and p["status"] == phone_setup.CANCELLED
            ):
                stop.wait(3)
                continue
            cfg = db.config()
            if cfg["farm"] and link_claim(p) and not db.halt:
                with port.lock:
                    port.resume_old_link()
                p = db.phone(pid)
                if not p:
                    break
            in_game = p["job"] == "farm" and bool(p["started"])
            running = (
                (p["online"] or in_game)
                and p["enabled"]
                and not p["guard"]
                and (cfg["farm"] or bool(p["job"]))
            )
            # A bounded, manual trial owns the phone until it has checked
            # its final balance. Never compete for its VSPhone screenshots.
            reserved = p["guard"] and p["job"] == "farm" and not p["enabled"]
            if (
                (p["online"] or in_game)
                and not reserved
                and (running or last_idle <= now() - BALANCE_INTERVAL)
            ):
                try:
                    with port.lock:
                        if db.phone(pid).get("job") == "onboard":
                            continue
                        if running:
                            port.tick()
                        else:
                            port.read()
                            if p["status"] == "Не получен кадр":
                                db.sql(
                                    "UPDATE phones SET status='' WHERE id=? AND job='' AND guard=0 AND status='Не получен кадр'",
                                    (pid,),
                                )
                    last_idle = now()
                except Exception as e:  # noqa: BLE001 - suspend all actions on this phone
                    current = db.phone(pid)
                    if not current:
                        break
                    if running and not (current["guard"] or db.halt or stop.is_set()):
                        if not isinstance(e, (Check, phone_link.Disconnected)):
                            db.log(f"Телефон {current['display_number']} · {port.phase} · {error_tag(e)}")
                        stop_job(
                            db,
                            current,
                            str(e)
                            if isinstance(e, (Check, phone_link.Disconnected))
                            else f"Нужна проверка · {error_tag(e)}",
                        )
                    elif not running:
                        port.status("Не получен кадр")
                        last_idle = now()
            # During play, the frame limiter already paces the loop. Never
            # accelerate idle, blocked, setup, delivery or settlement polling.
            if (
                running
                and (
                    port._recovery is None
                    or (
                        port._observation is not None
                        and port._observation.first is not None
                    )
                )
                and port._setup_wait is None
                and port.phase in ("playing", "await_deal", "farm_waiting")
                and p["job"] == "farm"
            ):
                stop.wait(0.05)
            else:
                stop.wait(1.05 if running else 3)
    finally:
        with port.lock:
            port.control.preview.close()
        p = db.phone(pid)
        if (
            db.refs.get(pid) != code
            and not stop.is_set()
            and p
            and p["job"] == "farm"
            and p["started"]
            and not p["guard"]
        ):
            stop_job(db, p, "Телефон изменился · проверьте партию")
