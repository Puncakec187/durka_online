"""Persistent live operations, isolated from the offline simulator."""

import hashlib
import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

import live_market as market
import opponents
import services

TRIAL_STATUS = "Проверка фарма · одна партия, 100 кр."

# Older workers protected interrupted matches under this exact message.
LINK_STOP = "Проверьте экран и связь с телефоном"
RECHECK_LINK = "Сверяю итог после обрыва связи"
RECHECK_DEAL = "Сверяю итог непрочитанной раздачи"
RECHECK_TIMEOUT = "Сверяю итог после истечения времени"
RECOVERABLE_STOPS = {
    LINK_STOP, RECHECK_LINK, RECHECK_DEAL, RECHECK_TIMEOUT,
    "Не подтверждена раздача · сверьте баланс",
    "Истекло время ожидания. Проверьте стол",
    "Неясный результат партии",
}


def farm_payout(delta, stake):
    return delta == -stake or 100 * delta == 96 * stake


def link_claim(p):
    """Old automatic stops that can be reconciled via the profile only."""
    return bool(
        p and p["enabled"] and p["online"] and p["guard"]
        and p["job"] == "farm" and not p["oid"] and p["started"]
        and p["stake"] in market.STAKES and type(p["baseline"]) is int
        and p["status"] in RECOVERABLE_STOPS
    )


def error_tag(exc):
    """Keep location and type, never payloads, signed URLs or local variables."""
    trace = exc.__traceback__
    while trace and trace.tb_next:
        trace = trace.tb_next
    tag = type(exc).__name__
    if trace:
        code = trace.tb_frame.f_code
        tag += f" · {Path(code.co_filename).name}:{trace.tb_lineno} {code.co_name}"
    status = getattr(exc, "status_code", None)
    if type(status) is int:
        tag += f" · код {status}"
    return tag


DEFAULTS = {
    "rate": 520,
    "title": market.DEFAULT_TITLE,
    "description": market.DEFAULT_DESC,
    "low": 100,
    "high": 100,
    "reserve": 0,
    "farm": False,
    "delivery": False,
    "auto_block": True,
    "losses": 3,
    "mode": "invite",
    "server": "",
    "chat": False,
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS options(k TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS drafts(amount INTEGER PRIMARY KEY, selected INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS phones(id INTEGER PRIMARY KEY, key TEXT UNIQUE, suffix TEXT, online INTEGER DEFAULT 0,
    enabled INTEGER DEFAULT 0, expires TEXT, balance INTEGER, seen INTEGER, coins INTEGER, phase TEXT DEFAULT '',
    status TEXT DEFAULT '', nick TEXT DEFAULT '', job TEXT DEFAULT '', opponent TEXT DEFAULT '', stake INTEGER DEFAULT 0,
    started INTEGER, baseline INTEGER, guard INTEGER DEFAULT 0, oid TEXT DEFAULT '', changed INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS removed_phones(id INTEGER PRIMARY KEY, key TEXT UNIQUE NOT NULL);
-- Number the complete current list before filtering online devices or paging.
-- Only id is stable enough for buttons, games, orders and device control.
CREATE TEMP VIEW IF NOT EXISTS numbered_phones AS
    SELECT *, row_number() OVER (ORDER BY id) AS display_number FROM phones;
CREATE TABLE IF NOT EXISTS orders(oid TEXT PRIMARY KEY, buyer TEXT, uid TEXT, ts INTEGER, amount INTEGER,
    kopecks INTEGER, state TEXT, stage TEXT, mode TEXT, lastmsg INTEGER DEFAULT 0, nick TEXT DEFAULT '',
    wallet INTEGER, phone INTEGER, stake INTEGER DEFAULT 0, verified INTEGER DEFAULT 0, touched INTEGER DEFAULT 0,
    note TEXT DEFAULT '', pending INTEGER DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS busy ON orders(phone) WHERE phone IS NOT NULL AND state='paid' AND stage IN ('assigned','play','review','receipt');
CREATE TABLE IF NOT EXISTS games(id INTEGER PRIMARY KEY, phone INTEGER, ts INTEGER, seconds INTEGER,
    delta INTEGER, opponent TEXT, oid TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS farm_reviews(id INTEGER PRIMARY KEY,phone INTEGER,ts INTEGER,
    started INTEGER,stake INTEGER,baseline INTEGER,balance INTEGER,seen INTEGER,
    phase TEXT,opponent TEXT,reason TEXT);
CREATE TABLE IF NOT EXISTS blocks(id INTEGER PRIMARY KEY, nick TEXT, norm TEXT UNIQUE, added INTEGER, source TEXT);
CREATE TABLE IF NOT EXISTS logs(id INTEGER PRIMARY KEY, ts INTEGER, note TEXT);
"""


def now():
    return int(time.time())


def norm(s):
    return " ".join(s.casefold().split())


def identifier(code):
    return hashlib.sha256(code.encode()).hexdigest()


def clear_unplayed(db, p, status, *, hold=False):
    """Release only this specific farm claim after a fresh, unchanged profile.

    Callers must have independently confirmed two identical profile counters.
    No games, wins, losses or opponent history are written for a missing deal.
    """
    result = db.execute(
        """UPDATE phones SET job='',opponent='',stake=0,started=NULL,baseline=NULL,
           guard=?,status=? WHERE id=? AND key=? AND job='farm' AND oid=''
           AND changed=? AND started IS ? AND stake=? AND stake>0 AND guard=?
           AND status=? AND phase='profile' AND balance=baseline AND baseline=?
           AND seen>=coalesce(started,changed) AND seen>=?""",
        (
            int(hold),
            status,
            p["id"],
            p["key"],
            p["changed"],
            p["started"],
            p["stake"],
            p["guard"],
            p["status"],
            p["baseline"],
            now() - 15,
        ),
    )
    return result.rowcount == 1


def day_start():
    return int(
        datetime.now(market.MSK)
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
    )


class Live:
    def __init__(self, path):
        self.diagnostics_dir = (
            None
            if str(path) == ":memory:"
            else Path(path).resolve().parent / "diagnostics"
        )
        self.lock = threading.RLock()
        self.db = sqlite3.connect(
            path, timeout=10, check_same_thread=False, isolation_level=None
        )
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.executemany(
            "INSERT OR IGNORE INTO drafts(amount) VALUES(?)",
            [(n,) for n in market.LOTS],
        )
        self.info = {
            "sales": 0,
            "vs": 0,
            "offers": None,
            "partial": False,
            "fp_error": "",
            "vs_error": "",
        }
        self.pins = {}
        self.refs = {}
        self.views = {}
        self.session_start = now()
        self.halt = False
        self.refresh = threading.Event()
        self.market_refresh = threading.Event()
        self.next_play = 0.0
        self.ports = {}
        self.dealt = {}  # pid -> reservation whose actual hand has been seen
        self.setups = {}
        self.active = set()
        self.current = set()
        self.notifications = []
        # A previous process may have been interrupted between sending and observing a result.
        self.sql(
            "UPDATE phones SET online=0,phase='',guard=CASE WHEN job NOT IN ('','onboard') THEN 1 ELSE guard END"
        )
        # Retain the reservation during a Google prompt. Only the owner can
        # resume it after restart, never replay a pending installation.
        import phone_setup

        phone_setup.pause_all(self)
        self.sql(
            "UPDATE phones SET status='Фарм на паузе' WHERE job='' AND guard=0 AND status='Поиск подходящего стола'"
        )
        self.sql(
            "UPDATE orders SET stage='review',note='Сверьте состояние после перезапуска',pending=0 WHERE state='paid' AND (pending=1 OR stage IN ('assigned','play') OR (stage='queue' AND mode='private'))"
        )
        for key in ("farm", "delivery", "chat"):
            self.set(key, False)

    def sql(self, statement, params=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(statement, params)]

    def one(self, statement, params=()):
        rows = self.sql(statement, params)
        return rows[0] if rows else {}

    def config(self):
        return {
            **DEFAULTS,
            **{
                r["k"]: json.loads(r["value"])
                for r in self.sql("SELECT * FROM options")
            },
        }

    def set(self, key, value):
        if key not in DEFAULTS:
            raise ValueError("Настройка недоступна")
        self.sql("INSERT OR REPLACE INTO options VALUES(?,?)", (key, json.dumps(value)))
        if hasattr(self, "refresh") and key in ("farm", "delivery", "chat"):
            self.refresh.set()

    def log(self, line, notify=False):
        with self.lock:
            self.sql("INSERT INTO logs(ts,note) VALUES(?,?)", (now(), line[:320]))
            self.sql("DELETE FROM logs WHERE id<=(SELECT MAX(id)-250 FROM logs)")
            if notify:
                self.notifications.append(line[:320])

    def phone(self, pid):
        return self.one("SELECT * FROM numbered_phones WHERE id=?", (pid,))

    def lobby_owner(self, pid, stake):
        """One pending public table per stake. 'started' is set BEFORE Ready."""
        with self.lock:
            for other in self.sql(
                """SELECT * FROM numbered_phones WHERE id<>? AND job='farm'
                   AND stake=? ORDER BY id""", (pid, stake)
            ):
                if not other["started"] or self.dealt.get(other["id"]) != self.reset_identity(other):
                    return other["display_number"]
        return None

    def exclusion(self, pid, name):
        with self.lock:
            return opponents.exclusion(self.db, pid, name)

    def removal_block(self, phone):
        """Only an idle, disabled device missing from a healthy online list qualifies."""
        if not phone or not phone["key"]:
            return "Телефона уже нет в списке."
        if phone["online"]:
            return "Телефон снова в сети."
        if self.info["vs_error"] or not self.info["vs"] or now() - self.info["vs"] > 90:
            return "Дождитесь успешной синхронизации с VSPhone."
        if (
            phone["job"]
            or phone["guard"]
            or phone["oid"]
            or phone["stake"]
            or phone["started"] is not None
            or phone["baseline"] is not None
            or self.one(
                "SELECT 1 FROM orders WHERE phone=? AND state='paid'", (phone["id"],)
            )
        ):
            return "Сначала завершите задание и проверьте незакрытые заказы."
        if phone["enabled"]:
            return "Сначала отключите телефон."
        return ""

    def remove_phone(self, pid, expected_key):
        """Forget the local device, reserving its ID for its historical records."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                phone = self.phone(pid)
                reason = self.removal_block(phone)
                if reason or phone["key"] != expected_key:
                    self.db.rollback()
                    return reason or "Список устройств изменился."
                self.sql(
                    "INSERT INTO removed_phones(id,key) VALUES(?,?)",
                    (pid, expected_key),
                )
                self.sql("DELETE FROM phones WHERE id=?", (pid,))
                self.log(
                    f"Телефон {phone['display_number']} · {phone['suffix']} удалён из списка Трефы"
                )
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
            self.refs.pop(pid, None)
            self.views.pop(pid, None)
            return ""

    def setup_reserved(self, controller, payload):
        with self.lock:
            if not self.setups:
                return False
            ref = payload.get("ref")
            device = controller.devices.get(ref) if ref else None
            return not device or bool(self.one(
                "SELECT 1 FROM phones WHERE key=? AND job='onboard'",
                (identifier(device["code"]),),
            ))

    def manual_action(self, controller, payload):
        with self.lock:
            if self.setup_reserved(controller, payload):
                raise ValueError("Сначала завершите настройку этого телефона в Telegram.")
            cfg = self.config()
            if (
                cfg["farm"]
                or cfg["delivery"]
                or self.one("SELECT 1 FROM phones WHERE job NOT IN ('','onboard') AND guard=0")
            ):
                raise ValueError(
                    "Сначала остановите автоматизацию через /pause в Telegram."
                )
            return controller.handle("action", payload)

    def block(self, name, source):
        name = opponents.cleaned(name)
        if not (1 <= len(name) <= 28) or not any(c.isalnum() or c == "_" for c in name):
            raise ValueError("Проверьте ник")
        self.sql(
            "INSERT OR IGNORE INTO blocks(nick,norm,added,source) VALUES(?,?,?,?)",
            (name, norm(name), now(), source),
        )

    def inventory(self):
        raw = services.vs_request("userPadList")
        rows = raw["list"] if isinstance(raw, dict) else raw
        public = services.phones(rows)
        if len(public) != len(rows):
            raise ValueError("Устройства")
        with self.lock:
            # Never reuse the number in old Telegram buttons for a different phone.
            removed = {
                r["key"]: r["id"] for r in self.sql("SELECT * FROM removed_phones")
            }
            ids = {r["key"]: r["id"] for r in self.sql("SELECT id,key FROM phones")}
            last_id = max([0, *ids.values(), *removed.values()])
            self.sql("UPDATE phones SET online=0")
            refs = {}
            for item, row in zip(public, rows):
                code = row["padCode"]
                key = identifier(code)
                online = int(item["status"] == "100")
                if key in removed and not online:
                    continue
                if key not in ids:
                    if key in removed:
                        ids[key] = removed[key]
                    else:
                        last_id += 1
                        ids[key] = last_id
                pid = ids[key]
                self.sql(
                    """INSERT INTO phones(id,key,suffix,online,expires) VALUES(?,?,?,?,?)
                ON CONFLICT(key) DO UPDATE SET online=excluded.online,expires=excluded.expires""",
                    (pid, key, item["code"], online, item["expires"]),
                )
                if key in removed:
                    self.sql("DELETE FROM removed_phones WHERE key=?", (key,))
                    removed.pop(key)
                refs[pid] = code
            # Keep the active worker through a partial inventory. The pad is
            # offline until a positive status for this exact key comes back.
            for p in self.sql(
                "SELECT id,key FROM phones WHERE job='farm' AND enabled=1 "
                "AND (started>0 OR stake>0) AND guard=0 AND online=0 AND oid=''"
            ):
                pid = p["id"]
                previous = self.refs.get(pid)
                if pid not in refs and previous and identifier(previous) == p["key"]:
                    refs[pid] = previous
            self.refs = refs
            self.info.update(vs=now(), vs_error="")

    def order(self, oid):
        return self.one("SELECT * FROM orders WHERE oid=?", (oid,))

    def update_order(self, oid, **fields):
        if not fields or not fields.keys() <= {
            "stage",
            "note",
            "phone",
            "stake",
            "wallet",
            "verified",
            "lastmsg",
            "nick",
            "pending",
        }:
            raise ValueError("Поля заказа")
        self.sql(
            "UPDATE orders SET "
            + ",".join(k + "=?" for k in fields)
            + ", touched=? WHERE oid=?",
            (*fields.values(), now(), oid),
        )

    def review(self, oid, reason):
        with self.lock:
            if self.order(oid).get("state") != "paid":
                return
            self.pins.pop(oid, None)
            self.update_order(oid, stage="review", note=reason, pending=0)
            self.sql("UPDATE phones SET guard=1,status=? WHERE oid=?", (reason, oid))
            self.log(f"Заказ #{oid} · {reason}", True)

    def ingest(self, rows, partial=False):
        with self.lock:
            cfg = self.config()
            for r in rows:
                oid = r["oid"]
                old = self.order(oid)
                ts = r["ts"]
                if not old:
                    stage = (
                        "new"
                        if r["amount"] and r["uid"] and ts and r["kopecks"] is not None
                        else "review"
                    )
                    if r["state"] != "paid":
                        stage = "archive"
                    self.sql(
                        """INSERT INTO orders(oid,buyer,uid,ts,amount,kopecks,state,stage,mode,touched)
                            VALUES(?,?,?,?,?,?,?,?,?,?)""",
                        (
                            oid,
                            r["buyer"],
                            r["uid"],
                            ts,
                            r["amount"],
                            r["kopecks"],
                            r["state"],
                            stage,
                            cfg["mode"],
                            now(),
                        ),
                    )
                    if r["state"] == "paid":
                        self.log(
                            f"FunPay · оплата #{oid} · {r['amount'] or 'проверьте номинал'}",
                            True,
                        )
                else:
                    if r["state"] != old["state"]:
                        self.sql(
                            "UPDATE orders SET state=?, stage='archive',pending=0 WHERE oid=?",
                            (r["state"], oid),
                        )
                        self.pins.pop(oid, None)
                        if old["phone"]:
                            self.sql(
                                "UPDATE phones SET guard=1,status='Статус заказа изменился',oid='' WHERE oid=?",
                                (oid,),
                            )
                    elif (
                        r["state"] == "paid"
                        and old["stage"] != "review"
                        and (r["amount"], r["uid"], r["kopecks"])
                        != (old["amount"], old["uid"], old["kopecks"])
                    ):
                        self.review(oid, "Изменились реквизиты заказа")
                if not ts or r["kopecks"] is None:
                    partial = True
            self.current = {r["oid"] for r in rows if r["state"] == "paid"}
            self.info.update(sales=now(), partial=partial, fp_error="")

    def sales(self):
        self.ingest(*market.poll(now()))

    def can_contact(self, oid):
        row = self.order(oid)
        return bool(
            self.config()["chat"]
            and row.get("state") == "paid"
            and not row["pending"]
            and oid in getattr(self, "current", set())
            and now() - self.info["sales"] < 90
            and not self.info["fp_error"]
        )

    def contact(self, oid):
        """Use a durable pending marker. A timeout is never a reason to send twice."""
        if not self.can_contact(oid):
            return
        order = self.order(oid)
        if (
            self.one(
                "SELECT COUNT(*) AS n FROM orders WHERE state='paid' AND uid=?",
                (order["uid"],),
            )["n"]
            != 1
        ):
            self.review(oid, "Несколько оплат одного покупателя")
            return
        msgs, send = market.chat_for(order)
        mid = max([m[0] for m in msgs] + [order["lastmsg"]])
        if order["stage"] == "progress":
            total = order["verified"]
            full = total >= order["amount"]
            if full:
                update = {"stage": "receipt"}
                text = f"По результатам партий начислено {total} кредитов. Проверьте баланс и подтвердите заказ на https://funpay.com/orders/{oid}/"
            elif order["mode"] == "private":
                update = {"stage": "room"}
                text = f"Передано {total} из {order['amount']}. Пришлите ставку и код следующего стола через |."
            else:
                update = {"stage": "queue"}
                text = f"Передано {total} из {order['amount']} кредитов. Ожидайте следующего приглашения."
        elif order["stage"] == "new":
            update = {"stage": "nick"}
            text = f"Оплата #{oid} принята. К выдаче {order['amount']:,} кредитов. Укажите точный ник в игре.".replace(
                ",", " "
            )
        elif order["stage"] == "assigned":
            p = self.phone(order["phone"])
            if not self.config()["delivery"] or not p or not p["online"] or p["guard"]:
                return
            if order["mode"] == "invite":
                text = f"Ваша очередь. Сервер «{self.config()['server']}». Добавьте в друзья игрока {p['nick']}. Примите приглашение и нажмите «Готов»."
            else:
                text = "Ваша очередь. Оставайтесь в приватной комнате до конца партии."
            update = {"stage": "play"}
        else:
            answers = [
                m for m in msgs if m[0] > order["lastmsg"] and m[1] == order["uid"]
            ]
            if not answers:
                return
            mid, _, body = answers[0]
            decision = market.reply(order, body)
            if not decision:
                self.update_order(
                    oid, lastmsg=mid, note="Ответ не распознан. Проверьте чат."
                )
                return
            update, text = decision
        with self.lock:
            if not self.can_contact(oid) or self.order(oid)["stage"] != order["stage"]:
                return
            self.update_order(oid, pending=1)
        try:
            send(text)
            with self.lock:
                latest = self.order(oid)
                if latest["state"] != "paid" or latest["stage"] != order["stage"]:
                    return
                if "pin" in update:
                    self.pins[oid] = update.pop("pin")
                self.update_order(oid, **update, lastmsg=mid, note="", pending=0)
        except Exception:  # noqa: BLE001 - never retry a write with an unknown outcome
            self.review(oid, "Нет подтверждения отправки. Проверьте чат")

    def readiness(self):
        """Check each phone independently. Balances cannot be pooled for one order."""
        with self.lock:
            cfg = self.config()
            issues, details, usable = [], [], 0
            invite = cfg["mode"] == "invite"
            if self.info["fp_error"] or now() - self.info["sales"] >= 90:
                issues.append("Обновите данные FunPay.")
            if self.info["vs_error"] or now() - self.info["vs"] >= 100:
                issues.append("Обновите данные VSPhone.")
            if invite and not cfg["server"]:
                issues.append("Укажите игровой сервер в настройках.")
            minimum = market.LOTS[0] + cfg["reserve"]
            for p in self.sql(
                "SELECT * FROM numbered_phones WHERE online=1 ORDER BY id"
            ):
                notes = []
                if not p["enabled"]:
                    notes.append("не выбран")
                if p["guard"] or p["job"]:
                    notes.append("нужна сверка" if p["guard"] else "занят")
                if invite and not p["nick"]:
                    notes.append("задайте ник")
                if (
                    p["balance"] is None
                    or p["phase"] != "profile"
                    or now() - (p["seen"] or 0) > 90
                ):
                    notes.append("откройте профиль и прочитайте экран")
                elif p["balance"] < minimum:
                    shortage = f"{minimum - p['balance']:,}".replace(",", " ")
                    notes.append(f"не хватает {shortage} кр.")
                if not notes:
                    usable += 1
                details.append(
                    f"Телефон {p['display_number']}  ·  "
                    + (", ".join(notes) or "базовые условия выполнены")
                )
            if not usable:
                issues.append("Нет свободного телефона для минимального заказа.")
            return issues, details

    def waiting_for(self, phone):
        cfg = self.config()
        if not cfg["delivery"] or phone["balance"] is None:
            return False
        return any(
            self.can_contact(row["oid"])
            and phone["balance"] - cfg["reserve"] >= row["amount"] - row["verified"]
            and (row["mode"] == "private" or (phone["nick"] and cfg["server"]))
            for row in self.sql(
                "SELECT * FROM orders WHERE stage='queue' AND state='paid'"
            )
        )

    def allocate(self):
        with self.lock:
            cfg = self.config()
            if not cfg["delivery"] or not cfg["chat"]:
                return
            for row in self.sql(
                "SELECT * FROM orders WHERE state='paid' AND stage='queue' ORDER BY ts"
            ):
                oid = row["oid"]
                if not self.can_contact(oid):
                    continue
                choices = [
                    s
                    for s in market.STAKES
                    if s <= min(row["wallet"], row["amount"] - row["verified"])
                ]
                if row["mode"] == "private":
                    if oid not in self.pins or row["stake"] not in choices:
                        self.review(oid, "Проверьте код комнаты и остаток к выдаче")
                        continue
                    choices = [row["stake"]]
                if not choices:
                    self.review(
                        oid,
                        "Недостаточен баланс покупателя или остаток меньше минимальной ставки",
                    )
                    continue
                for p in self.sql(
                    "SELECT * FROM phones WHERE online=1 AND guard=0 AND enabled=1 AND job='' AND phase='profile' AND seen>=? ORDER BY balance DESC",
                    (now() - 90,),
                ):
                    if (
                        p["balance"] is None
                        or p["balance"] - cfg["reserve"]
                        < row["amount"] - row["verified"]
                        or (
                            row["mode"] == "invite"
                            and (not p["nick"] or not cfg["server"])
                        )
                    ):
                        continue
                    self.db.execute("BEGIN IMMEDIATE")
                    try:
                        self.update_order(
                            oid, stage="assigned", phone=p["id"], stake=choices[-1]
                        )
                        self.sql(
                            "UPDATE phones SET job='delivery',oid=?,stake=?,opponent=?,changed=? WHERE id=?",
                            (oid, choices[-1], row["nick"], now(), p["id"]),
                        )
                        self.db.commit()
                    except Exception:
                        self.db.rollback()
                        raise
                    break

    def reset_token(self, p):
        """Bind the confirmation to the guarded assignment, not a balance reading."""
        if (
            not p
            or not p["guard"]
            or p["oid"]
            or p["job"] == "farm"
            and (not p["enabled"] or p["status"] == TRIAL_STATUS)
            or p["job"] not in ("", "farm")
            and not (
                p["job"] == "delivery" and p["status"] == "Статус заказа изменился"
            )
            or self.one(
                "SELECT 1 FROM orders WHERE phone=? AND state='paid'", (p["id"],)
            )
        ):
            return ""
        return self.reset_identity(p)

    @staticmethod
    def reset_identity(p):
        fields = ("key", "changed", "job", "started", "stake", "baseline")
        return identifier(json.dumps([p[k] for k in fields]))

    def reset_guard(self, pid, token):
        """Never discard the only evidence of a started game when releasing a guard."""
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                p = self.phone(pid)
                if not token or token != self.reset_token(p):
                    raise ValueError("Задание изменилось")
                port = self.ports.get(pid)
                if port:
                    port.reset()
                message = ""
                if p["job"] == "delivery" and p["started"]:
                    # The order stopped being payable mid-game. Explicit
                    # release is not proof of delivery or farm income.
                    message = "Заказ снят с выдачи. Перевод не подтверждён."
                    self.log(
                        f"Телефон {p['display_number']} · {message} Старт {p['started']} · ставка {p['stake']} · баланс {p['baseline']} → {p['balance']}"
                    )
                if p["job"] == "farm" and p["started"]:
                    stamp = now()
                    stake = p["stake"]
                    seen = p["seen"] or 0
                    delta = None
                    if (
                        p["online"]
                        and p["phase"] == "profile"
                        and 0 <= stamp - seen <= 90
                        and 0 < seen - p["started"] <= 1200
                        and stake in market.STAKES
                        and type(p["baseline"]) is int
                        and p["baseline"] >= stake
                        and type(p["balance"]) is int
                        and p["balance"] >= 0
                    ):
                        delta = p["balance"] - p["baseline"]
                    # Only the full stake loss or the observed 96% payout is
                    # unambiguous. A stale/unchanged balance is not a draw.
                    if delta is not None and (
                        delta == -stake or 100 * delta == 96 * stake
                    ):
                        self._insert_game(p, delta, seen)
                        message = f"Партия сверена по профилю · {delta:+} кр."
                    else:
                        self._save_review(p, stamp, p["status"])
                        message = "Результат не подтверждён. Партия сохранена для ручной сверки."
                    self.log(
                        f"Телефон {p['display_number']} · {message} Старт {p['started']} · ставка {stake} · баланс {p['baseline']} → {p['balance']}"
                    )
                self.sql(
                    """UPDATE phones SET guard=0,job='',started=NULL,status='',enabled=0,
                       baseline=NULL,stake=0,opponent='' WHERE id=? AND oid='' AND guard=1""",
                    (pid,),
                )
                self.db.commit()
                return message
            except Exception:
                self.db.rollback()
                raise

    def _save_review(self, p, stamp, reason):
        self.sql(
            """INSERT INTO farm_reviews(phone,ts,started,stake,baseline,balance,
               seen,phase,opponent,reason) VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (p["id"], stamp, p["started"], p["stake"], p["baseline"], p["balance"],
             p["seen"], p["phase"], p["opponent"], reason),
        )

    def reconcile_link(self, pid, owner, reason=RECHECK_LINK):
        """Close a disconnected claim once. Never infer a draw from a stale balance."""
        with self.lock:
            p = self.phone(pid)
            stamp = now()
            if (
                self.halt or not p or not p["online"] or not p["enabled"]
                or p["guard"] or p["oid"] or p["job"] != "farm"
                or not p["started"] or self.reset_identity(p) != owner
                or p["stake"] not in market.STAKES or p["phase"] != "profile"
                or not p["seen"] or not 0 <= stamp - p["seen"] <= 15
                or p["seen"] < p["started"] or type(p["baseline"]) is not int
                or type(p["balance"]) is not int or p["balance"] < 0
                or p["baseline"] < p["stake"]
                or self.one("SELECT 1 FROM orders WHERE phone=? AND state='paid'", (pid,))
            ):
                return False
            delta = p["balance"] - p["baseline"]
            if abs(delta) > p["stake"]:
                return False
            if (0 < p["seen"] - p["started"] <= 1200
                    and farm_payout(delta, p["stake"])):
                self.record(pid, delta)
                message = f"Партия сверена по профилю · {delta:+} кр."
            else:
                message = "Баланс подтверждён · результат сохранён на сверку"
                self.db.execute("BEGIN IMMEDIATE")
                try:
                    self._save_review(p, stamp, reason)
                    self.sql(
                        """UPDATE phones SET job='',started=NULL,opponent='',stake=0,
                           baseline=NULL,status=? WHERE id=?""", (message, pid)
                    )
                    self.db.commit()
                except Exception:
                    self.db.rollback()
                    raise
            self.log(f"Телефон {p['display_number']} · {message}")
            return True

    def _insert_game(self, p, delta, stamp):
        self.sql(
            "INSERT INTO games(phone,ts,seconds,delta,opponent,oid) VALUES(?,?,?,?,?,?)",
            (
                p["id"],
                stamp,
                max(0, stamp - p["started"]),
                delta,
                norm(p["opponent"]),
                p["oid"],
            ),
        )

    def record(self, pid, delta, net=None):
        with self.lock:
            p = self.phone(pid)
            if not p or not p["started"]:
                return
            self.db.execute("BEGIN IMMEDIATE")
            try:
                self._insert_game(p, delta, now())
                self.sql(
                    "UPDATE phones SET started=NULL,job='',oid='',opponent='',stake=0,baseline=NULL,status='Партия завершена' WHERE id=?",
                    (pid,),
                )
                if p["oid"]:
                    order = self.order(p["oid"])
                    if (
                        order["state"] == "paid"
                        and order["stage"] == "play"
                        and order["phone"] == pid
                        and type(net) is int
                        and 0 < net <= -delta
                        and -delta == p["stake"]
                        and net <= order["amount"] - order["verified"]
                    ):
                        self.update_order(
                            p["oid"],
                            verified=order["verified"] + net,
                            wallet=order["wallet"] + net,
                            stage="progress",
                            phone=None,
                            note="",
                        )
                        self.sql("UPDATE phones SET guard=0 WHERE id=?", (pid,))
                    else:
                        self.update_order(
                            p["oid"],
                            stage="review",
                            note="Нет точного подтверждения выигрыша",
                        )
                        self.sql(
                            "UPDATE phones SET guard=1,oid=?,status='Сверьте заказ' WHERE id=?",
                            (p["oid"], pid),
                        )
                self.db.commit()
            except Exception:
                self.db.rollback()
                raise
            if p["oid"]:
                order = self.order(p["oid"])
                self.log(
                    f"Заказ #{p['oid']} · "
                    + (
                        "нужна сверка"
                        if order["stage"] == "review"
                        else f"передано {order['verified']} из {order['amount']}"
                    ),
                    True,
                )
            elif (delta < 0 and p["opponent"] and not opponents.clipped(p["opponent"])
                  and self.config()["auto_block"]):
                stats = self.one(
                    "SELECT sum(delta<0) l,sum(delta>0) w FROM games WHERE opponent=? AND oid=''",
                    (norm(p["opponent"]),),
                )
                if stats["l"] >= self.config()["losses"] and stats["l"] > stats["w"]:
                    self.block(p["opponent"], "бот")

    def stats(self, start):
        sums = self.one(
            """SELECT count(*) n,coalesce(sum(kopecks),0) money,coalesce(sum(amount),0) credits
          FROM orders WHERE ts>=? AND state='closed'""",
            (start,),
        )
        games = self.one(
            """SELECT count(*) games,coalesce(sum(delta>0),0) wins,coalesce(sum(max(delta,0)),0) won,
           coalesce(sum(min(delta,0)),0) lost,coalesce(sum(delta),0) total,coalesce(sum(seconds),0) seconds
           FROM games WHERE ts>=? AND oid=''""",
            (start,),
        )
        return dict(**sums, **games)

    def summary(self):
        with self.lock:
            day = day_start()
            rows = self.sql(
                """SELECT id,display_number,suffix,online,enabled,expires,balance,seen,coins,phase,status,job,stake,guard,
                  (SELECT coalesce(sum(delta),0) FROM games g WHERE g.phone=p.id AND oid='' AND ts>=?) gain
                  FROM numbered_phones p ORDER BY id""",
                (day,),
            )
            cnt = self.one(
                "SELECT count(*) pending,coalesce(sum(stage='review'),0) review FROM orders WHERE state='paid'"
            )
            return {
                **self.info,
                **cnt,
                "phones": rows,
                "today": self.stats(day),
                "week": self.stats(day - 6 * 86400),
                "drafts": self.one("SELECT count(*) n FROM drafts WHERE selected=1")[
                    "n"
                ],
                "farm": self.config()["farm"],
                "delivery": self.config()["delivery"],
                "chat": self.config()["chat"],
            }

    def start_monitors(self, stop):
        import live_phone

        with self.lock:
            for p in self.sql("SELECT id FROM phones WHERE online=1"):
                pid = p["id"]
                if pid in self.active or pid not in self.refs:
                    continue
                self.active.add(pid)
                try:
                    threading.Thread(
                        name=f"VSPhone-{pid}",
                        target=live_phone.monitor,
                        args=(self, stop, pid, self.refs[pid]),
                        daemon=True,
                    ).start()
                except (RuntimeError, OSError):
                    # A failed launch must not reserve this device forever
                    # or prevent starting the rest of the available phones.
                    self.active.discard(pid)
                    self.sql(
                        "UPDATE phones SET status='Повторяю запуск наблюдения' WHERE id=? AND guard=0 AND job=''",
                        (pid,),
                    )

    def play_delay(self):
        """Stagger simultaneous touches without locking during I/O or sleep."""
        with self.lock:
            stamp = time.monotonic()
            start = max(self.next_play, stamp)
            self.next_play = start + 0.20
            return start - stamp

    def watch(self, stop):
        """Phone availability and worker startup must never wait for FunPay."""
        next_vs = 0
        vs_delay = 1
        while not stop.is_set():
            force = self.refresh.is_set()
            if force:
                self.refresh.clear()
                self.market_refresh.set()
            if services.connected()["vs"] and (force or now() >= next_vs):
                try:
                    recovering = bool(self.info["vs_error"])
                    self.inventory()
                    if recovering:
                        self.log("VSPhone · список устройств снова получен")
                except Exception as exc:  # noqa: BLE001 - inventory retries independently
                    # A failed list request says nothing about an individual pad.
                    # Retain only recent positive observations, never renew the stamp.
                    with self.lock:
                        age = now() - self.info["vs"]
                        recent = (
                            isinstance(exc, (services.TemporaryError, ConnectionError, TimeoutError))
                            and self.info["vs"] and 0 <= age < 100
                        )
                        if not self.info["vs_error"] or vs_delay == 8:
                            self.log(f"VSPhone · список устройств · {error_tag(exc)} · повтор через {vs_delay} с")
                        self.info["vs_error"] = "Повторяю запрос списка VSPhone"
                        if not recent:
                            self.sql("UPDATE phones SET online=0")
                    next_vs = now() + vs_delay
                    vs_delay = min(vs_delay * 2, 15)
                else:
                    vs_delay = 1
                    offline_game = self.one(
                        "SELECT 1 FROM phones WHERE job='farm' AND online=0 AND (guard=0 OR status=?)",
                        (TRIAL_STATUS,),
                    )
                    next_vs = now() + (3 if offline_game else 45)
            try:
                self.start_monitors(stop)
            except Exception:  # noqa: BLE001 - retry worker startup on the next tick
                self.info["vs_error"] = "Проверьте запуск наблюдения за телефонами"
            stop.wait(1)

    def watch_market(self, stop):
        next_sales = next_lots = next_chat = 0
        while not stop.is_set():
            force = self.market_refresh.is_set()
            if force:
                self.market_refresh.clear()
            if services.connected()["funpay"] and (force or now() >= next_sales):
                try:
                    self.sales()
                except Exception:  # noqa: BLE001 - keep other providers running
                    self.info["fp_error"] = "Продажи не обновлены"
                next_sales = now() + 45
            if stop.is_set():
                break
            if services.connected()["funpay"] and (force or now() >= next_lots):
                try:
                    self.info["offers"] = market.count_offers()
                except Exception:  # noqa: BLE001 - missing counts are displayed as unknown
                    self.info["offers"] = None
                next_lots = now() + 300
            try:
                if not stop.is_set() and self.config()["chat"] and now() >= next_chat:
                    self.allocate()
                    for row in self.sql(
                        "SELECT oid FROM orders WHERE state='paid' AND stage IN ('new','nick','nick_ok','balance','balance_ok','room','assigned','progress') ORDER BY touched LIMIT 8"
                    ):
                        if stop.is_set():
                            break
                        try:
                            self.sql(
                                "UPDATE orders SET touched=? WHERE oid=?",
                                (now(), row["oid"]),
                            )
                            self.contact(row["oid"])
                        except Exception:  # noqa: BLE001 - isolate buyer-specific errors
                            self.update_order(
                                row["oid"], note="Не удалось проверить чат покупателя"
                            )
                    next_chat = now() + 10
            except Exception:  # noqa: BLE001 - stop processing until next successful poll
                self.info["fp_error"] = "Проверьте обработку заказов"
            stop.wait(1)


def run(live, stop, health):
    import live_ui

    threading.Thread(
        target=live.watch, args=(stop,), name="VSPhone-inventory", daemon=True
    ).start()
    threading.Thread(
        target=live.watch_market, args=(stop,), name="FunPay", daemon=True
    ).start()
    while not stop.is_set():
        health["live"] = live.summary()
        if services.connected()["telegram"]:
            live_ui.poll(live, stop, health)
        else:
            stop.wait(3)
