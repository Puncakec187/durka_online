"""All test operations are serialized by SQLite. No external side effects."""

import csv
import io
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path

from cards import duel

LOTS = (10000, 25000, 50000, 100000, 200000, 250000, 500000, 1000000, 2000000, 5000000)
DEFAULTS = {
    "rate": 30000,
    "reserve": 100000,
    "stake": 10000,
    "limit": 500000,
    "fee": 5,
    "farming": 1,
    "delivery": 1,
    "running": 0,
}
STATUSES = {
    "nick": "Нужен ник",
    "confirm": "Проверка ника",
    "balance": "Нужен баланс",
    "verify": "Проверка баланса",
    "queued": "В очереди",
    "sending": "Выдача",
    "done": "Выдан",
    "cancelled": "Отменён",
    "review": "Нужна сверка",
}
SCHEMA = """
CREATE TABLE IF NOT EXISTS options(k TEXT PRIMARY KEY, v INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS devices(id INTEGER PRIMARY KEY, name TEXT UNIQUE, balance INTEGER CHECK(balance>=0),
 enabled INTEGER DEFAULT 1, games INTEGER DEFAULT 0, wins INTEGER DEFAULT 0, delta INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS lots(amount INTEGER PRIMARY KEY, enabled INTEGER);
CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, created INTEGER, buyer TEXT, amount INTEGER,
 price INTEGER, status TEXT, nick TEXT DEFAULT '', wallet INTEGER DEFAULT 0,
 delivered INTEGER DEFAULT 0 CHECK(delivered>=0 AND delivered<=amount),
 spent INTEGER DEFAULT 0, device INTEGER REFERENCES devices(id), fee INTEGER, cap INTEGER, 
 CHECK(status!='done' OR delivered=amount));
CREATE UNIQUE INDEX IF NOT EXISTS one_transfer ON orders(device) WHERE status IN ('sending','review');
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY, oid TEXT REFERENCES orders(id),
 ts INTEGER, author TEXT, body TEXT);
CREATE TABLE IF NOT EXISTS seen(key TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS journal(id INTEGER PRIMARY KEY,ts INTEGER,kind TEXT,body TEXT);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,ts INTEGER,balance INTEGER,gain INTEGER,delivered INTEGER);
CREATE TABLE IF NOT EXISTS steps(id INTEGER PRIMARY KEY, ts INTEGER, device INTEGER, oid TEXT,
 change INTEGER, credits INTEGER, seed INTEGER);
"""


def integer(v, low, high, field="Значение"):
    if type(v) is not int or not low <= v <= high:
        raise ValueError(f"{field} должно быть от {low} до {high}")
    return v


def boolean(v):
    if type(v) is not bool:
        raise ValueError("Нужен переключатель")
    return int(v)


def now():
    return int(time.time())


def rows(db, sql, *args):
    return [dict(row) for row in db.execute(sql, args)]


def config(db):
    return dict(db.execute("SELECT k,v FROM options"))


def price(rate, n):
    return (rate * n + 500000) // 1000000


def gross(net, fee):
    return (net * 100 + 99 - fee) // (100 - fee)


def log(db, text, kind="system"):
    db.execute("INSERT INTO journal(ts,kind,body) VALUES(?,?,?)", (now(), kind, text))


def message(db, oid, text, author="bot"):
    db.execute(
        "INSERT INTO messages(oid,ts,author,body) VALUES(?,?,?,?)", (oid, now(), author, text)
    )


def checkpoint(db):
    db.execute(
        """INSERT INTO history(ts,balance,gain,delivered)
        SELECT ?,SUM(balance),SUM(delta),(SELECT COALESCE(SUM(delivered),0) FROM orders) FROM devices""",
        (now(),),
    )
    db.execute("DELETE FROM history WHERE id <= (SELECT MAX(id)-360 FROM history)")
    db.execute("DELETE FROM journal WHERE id <= (SELECT MAX(id)-1000 FROM journal)")
    db.execute("DELETE FROM steps WHERE oid IS NULL AND id <= (SELECT MAX(id)-5000 FROM steps)")


def order(db, oid):
    result = db.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()
    if not result:
        raise ValueError("Заказ не найден")
    return result


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=10)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        with self.tx() as db:
            db.executemany("INSERT OR IGNORE INTO options VALUES(?,?)", DEFAULTS.items())
            db.execute("UPDATE options SET v=0 WHERE k='running'")
            db.executemany(
                "INSERT OR IGNORE INTO lots VALUES(?,?)", [(n, int(n <= 1000000)) for n in LOTS]
            )
            if not db.execute("SELECT 1 FROM devices").fetchone():
                db.executemany(
                    "INSERT INTO devices(name,balance) VALUES(?,?)",
                    [("Trefa_01", 1800000), ("Trefa_02", 900000)],
                )
                checkpoint(db)
                log(db, "Открыт тестовый контур. Арендованных телефонов он не использует.")
            log(db, "Панель запущена. Автоматические действия на паузе.")

    @contextmanager
    def tx(self, write=True):
        with closing(sqlite3.connect(self.path, timeout=8)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def snapshot(self):
        with self.tx(False) as db:
            cfg = config(db)
            lots = rows(db, "SELECT * FROM lots ORDER BY amount")
            for lot in lots:
                lot["price"] = price(cfg["rate"], lot["amount"])
            return {
                "settings": cfg,
                "devices": rows(db, "SELECT * FROM devices"),
                "lots": lots,
                "orders": rows(
                    db,
                    "SELECT * FROM orders ORDER BY status IN ('done','cancelled'),rowid DESC LIMIT 200",
                ),
                "history": rows(
                    db,
                    "SELECT * FROM (SELECT * FROM history ORDER BY id DESC LIMIT 60) ORDER BY id",
                ),
                "journal": rows(db, "SELECT * FROM journal ORDER BY id DESC LIMIT 60"),
                "stats": rows(
                    db,
                    """SELECT COUNT(*) AS total,
                              COUNT(CASE WHEN status='done' THEN 1 END) AS closed,
                              COUNT(CASE WHEN status NOT IN ('done','cancelled') THEN 1 END) AS pending,
                              COALESCE(SUM(delivered),0) AS sent,
                              COALESCE(SUM(CASE WHEN status='done' THEN price END),0) AS revenue FROM orders""",
                )[0],
                "labels": STATUSES,
            }

    def thread(self, oid):
        with self.tx(False) as db:
            return {
                "order": dict(order(db, oid)),
                "messages": rows(db, "SELECT * FROM messages WHERE oid=? ORDER BY id", oid),
            }

    def export(self):
        buff = io.StringIO(newline="")
        writer = csv.writer(buff, delimiter=";")
        writer.writerow(
            [
                "Заказ",
                "Создан",
                "Покупатель",
                "Ник",
                "Запрошено",
                "Выдано",
                "Списано",
                "Стоимость в копейках",
                "Статус",
            ]
        )
        with self.tx(False) as db:
            for r in db.execute("SELECT * FROM orders ORDER BY rowid DESC"):
                writer.writerow(
                    [
                        r["id"],
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["created"])),
                        r["buyer"],
                        r["nick"],
                        r["amount"],
                        r["delivered"],
                        r["spent"],
                        r["price"],
                        STATUSES[r["status"]],
                    ]
                )
        return buff.getvalue().encode("utf-8-sig")

    def create(self, amount, buyer, key, auto=False):
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{6,64}", key):
            raise ValueError("Неверный номер тестовой оплаты")
        if not isinstance(buyer, str) or not re.fullmatch(r"[\w]{2,24}", buyer):
            raise ValueError("Имя покупателя должно содержать 2–24 буквы, цифры или подчёркивания")
        integer(amount, 1, max(LOTS))
        oid = "D-" + key
        with self.tx() as db:
            old = db.execute("SELECT * FROM orders WHERE id=?", (oid,)).fetchone()
            if old:
                if old["amount"] != amount or old["buyer"] != buyer:
                    raise ValueError("Этот номер оплаты уже занят другим заказом")
                return oid
            if not db.execute(
                "SELECT 1 FROM lots WHERE enabled AND amount=?", (amount,)
            ).fetchone():
                raise ValueError("Выберите включённый лот")
            if (
                db.execute(
                    "SELECT COUNT(*) FROM orders WHERE status NOT IN ('done','cancelled')"
                ).fetchone()[0]
                >= 100
            ):
                raise ValueError("Очередь заполнена")
            c = config(db)
            db.execute(
                """INSERT INTO orders(id,created,buyer,amount,price,status,fee,cap)
                        VALUES(?,?,?,?,?,'nick',?,?)""",
                (oid, now(), buyer, amount, price(c["rate"], amount), c["fee"], c["limit"]),
            )
            message(
                db,
                oid,
                f"Тестовая оплата получена. К выдаче {amount:,} кредитов. Укажите игровой ник.".replace(
                    ",", " "
                ),
            )
            log(db, f"{oid} · {buyer} · тестовая оплата {amount:,} кр.".replace(",", " "), "order")
            if auto:
                for value in ("Player_" + key[:6], "+", "110000", "+"):
                    self._reply(db, oid, value)
            return oid

    def reply(self, oid, text, uid):
        if not isinstance(uid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{6,80}", uid):
            raise ValueError("Некорректный ID реплики")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 48:
            raise ValueError("Введите от 1 до 48 символов")
        with self.tx() as db:
            if db.execute("INSERT OR IGNORE INTO seen VALUES(?)", (oid + ":" + uid,)).rowcount:
                self._reply(db, oid, text.strip())

    def _reply(self, db, oid, text):
        r = order(db, oid)
        phase, nick, wallet = r["status"], r["nick"], r["wallet"]
        if phase == "nick":
            if not re.fullmatch(r"[\w][\w .-]{1,23}", text):
                raise ValueError("Ник содержит от 2 до 24 символов и начинается с буквы или цифры")
            nick, phase, answer = (
                text,
                "confirm",
                f"Ваш ник {text}? Отправьте + для подтверждения или - для исправления.",
            )
        elif phase in ("confirm", "verify"):
            if text not in ("+", "-"):
                raise ValueError("Введите + или -")
            if phase == "confirm" and text == "-":
                phase, answer = "nick", "Укажите игровой ник ещё раз."
            elif phase == "confirm" or text == "-":
                phase, answer = (
                    "balance",
                    "Сколько у вас сейчас кредитов? Введите положительное целое число.",
                )
            else:
                phase, answer = "queued", "Заказ в очереди. Ждите назначения свободного игрока."
                log(db, oid + " · поставлен в очередь", "order")
        elif phase == "balance":
            digits = text.replace(" ", "")
            if not re.fullmatch(r"[0-9]{1,10}", digits):
                raise ValueError("Баланс должен быть целым числом")
            wallet = integer(int(digits), 1, 1_000_000_000, "Баланс")
            phase, answer = (
                "verify",
                f"Баланс {wallet} кр.? Подтвердите знаком + или исправьте знаком -.",
            )
        else:
            raise ValueError("На текущем этапе ответ не нужен")
        message(db, oid, text, "buyer")
        message(db, oid, answer)
        db.execute(
            "UPDATE orders SET status=?,nick=?,wallet=? WHERE id=?", (phase, nick, wallet, oid)
        )

    def control(self, action, data):
        with self.tx() as db:
            if action in ("running", "farming", "delivery"):
                enable = boolean(data["enabled"])
                db.execute("UPDATE options SET v=? WHERE k=?", (enable, action))
                label = {"running": "Симуляция", "farming": "Автофарм", "delivery": "Автовыдача"}[
                    action
                ]
                log(db, label + (" · запуск" if enable else " · пауза"))
            elif action == "topup":
                idx = integer(data["id"], 1, 9999)
                amount = integer(data["amount"], 1, 10_000_000)
                key = data["key"]
                if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{6,80}", key):
                    raise ValueError("Неверный номер пополнения")
                if not db.execute(
                    "INSERT OR IGNORE INTO seen VALUES(?)", ("topup:" + key,)
                ).rowcount:
                    return
                if not db.execute(
                    "UPDATE devices SET balance=balance+? WHERE id=? AND balance+?<=1000000000",
                    (amount, idx, amount),
                ).rowcount:
                    raise ValueError("Не удалось пополнить баланс. Максимум — миллиард кредитов.")
                checkpoint(db)
                log(db, f"Игрок № {idx} · добавлено {amount:,} тестовых кредитов".replace(",", " "))
            elif action == "device":
                idx = integer(data["id"], 1, 9999)
                if self._busy(db, idx):
                    raise ValueError("Сначала завершите выдачу или сверьте остаток")
                if not db.execute(
                    "UPDATE devices SET enabled=? WHERE id=?", (boolean(data["enabled"]), idx)
                ).rowcount:
                    raise ValueError("Игрок не найден")
                log(db, f"Обновлён статус игрока № {idx}")
            elif action == "cancel":
                o = order(db, data["id"])
                if o["status"] in ("done", "cancelled", "review"):
                    raise ValueError("Заказ уже обработан")
                status = "review" if o["delivered"] else "cancelled"
                db.execute("UPDATE orders SET status=? WHERE id=?", (status, o["id"]))
                log(db, o["id"] + " · " + STATUSES[status], "order")
                message(db, o["id"], "Операция остановлена. " + STATUSES[status] + ".")
            elif action == "reconcile":
                o = order(db, data["id"])
                if o["status"] != "review" or o["delivered"] != data["delivered"]:
                    raise ValueError("Данные изменились, откройте заказ снова")
                status = "sending" if boolean(data["resume"]) else "cancelled"
                db.execute("UPDATE orders SET status=? WHERE id=?", (status, o["id"]))
                message(db, o["id"], "Сверка завершена. " + STATUSES[status] + ".")
                log(db, o["id"] + " · после сверки · " + STATUSES[status], "order")
            elif action == "settings":
                limits = {
                    "rate": (100, 10_000_000),
                    "reserve": (0, 100_000_000),
                    "stake": (1, 500_000),
                    "limit": (1, 500_000),
                    "fee": (0, 40),
                }
                values = {k: integer(data[k], *v) for k, v in limits.items()}
                if values["stake"] > values["limit"]:
                    raise ValueError("Ставка не должна превышать лимит")
                if db.execute(
                    "SELECT 1 FROM orders WHERE status IN ('sending','review')"
                ).fetchone() and (
                    values["reserve"] != config(db)["reserve"]
                    or values["limit"] != config(db)["limit"]
                ):
                    raise ValueError("Во время выдачи нельзя менять резерв и лимит")
                active = data["lots"]
                if not isinstance(active, list) or any(
                    type(n) is not int or n not in LOTS for n in active
                ):
                    raise ValueError("Неизвестный номинал")
                db.executemany(
                    "UPDATE options SET v=? WHERE k=?", [(v, k) for k, v in values.items()]
                )
                db.executemany(
                    "UPDATE lots SET enabled=? WHERE amount=?",
                    [(int(n in active), n) for n in LOTS],
                )
                log(db, "Настройки сохранены. Стоимость принятых заказов не изменилась.")
            else:
                raise ValueError("Неизвестная команда")

    @staticmethod
    def _busy(db, idx):
        return db.execute(
            "SELECT 1 FROM orders WHERE device=? AND status IN ('sending','review')", (idx,)
        ).fetchone()

    def tick(self):
        with self.tx() as db:
            cfg = config(db)
            if not cfg["running"]:
                return
            devices = rows(db, "SELECT * FROM devices WHERE enabled ORDER BY balance DESC, id")
            if cfg["delivery"]:
                pending = rows(db, "SELECT * FROM orders WHERE status='queued' ORDER BY rowid")
                for o in pending:
                    if db.execute(
                        """SELECT 1 FROM orders WHERE (nick=? OR buyer=?)
                                     AND status IN ('sending','review')""",
                        (o["nick"], o["buyer"]),
                    ).fetchone():
                        continue
                    for d in devices:
                        if self._busy(db, d["id"]):
                            continue
                        # Cumulative fee rounding keeps the total independent of chunk sizes.
                        if d["balance"] - cfg["reserve"] < gross(o["amount"], o["fee"]):
                            continue
                        db.execute(
                            "UPDATE orders SET status='sending',device=? WHERE id=?",
                            (d["id"], o["id"]),
                        )
                        message(db, o["id"], f"В симуляторе назначен {d['name']}. Начинаю выдачу.")
                        log(db, o["id"] + " → " + d["name"], "order")
                        break
            for d in devices:
                idx = d["id"]
                if self._busy(db, idx):
                    if cfg["delivery"]:
                        o = db.execute(
                            "SELECT * FROM orders WHERE device=? AND status='sending'", (idx,)
                        ).fetchone()
                        if o:
                            self._transfer(db, d, o, cfg)
                elif cfg["farming"] and d["balance"] - cfg["reserve"] >= cfg["stake"]:
                    seed = secrets.randbits(48)
                    result = duel(seed)
                    change = (
                        cfg["stake"] * (100 - cfg["fee"]) // 100
                        if result > 0
                        else result * cfg["stake"]
                    )
                    db.execute(
                        """UPDATE devices SET balance=balance+?,delta=delta+?,games=games+1,wins=wins+?
                                  WHERE id=?""",
                        (change, change, int(result > 0), idx),
                    )
                    db.execute(
                        "INSERT INTO steps(ts,device,change,credits,seed) VALUES(?,?,?,0,?)",
                        (now(), idx, change, seed),
                    )
            checkpoint(db)

    @staticmethod
    def _transfer(db, d, o, cfg):
        cap = min(o["cap"], cfg["limit"], o["wallet"] + o["delivered"])
        target = min(o["amount"], (o["spent"] + cap) * (100 - o["fee"]) // 100)
        credit = target - o["delivered"]
        cost = gross(target, o["fee"]) - o["spent"]
        if credit <= 0 or cost <= 0 or cost > cap or d["balance"] - cost < cfg["reserve"]:
            db.execute("UPDATE orders SET status='review' WHERE id=?", (o["id"],))
            log(db, o["id"] + " · не хватает баланса или лимита, требуется сверка", "order")
            message(db, o["id"], "Выдача приостановлена. Проверьте лимит ставки и баланс.")
            return
        status = "done" if target == o["amount"] else "sending"
        db.execute("UPDATE devices SET balance=balance-? WHERE id=?", (cost, d["id"]))
        db.execute(
            "UPDATE orders SET delivered=?, spent=spent+?,status=? WHERE id=?",
            (target, cost, status, o["id"]),
        )
        db.execute(
            "INSERT INTO steps(ts,device,oid,change,credits) VALUES(?,?,?,?,?)",
            (now(), d["id"], o["id"], -cost, credit),
        )
        message(db, o["id"], f"Передано {target:,} из {o['amount']:,} кр.".replace(",", " "))
        if status == "done":
            message(db, o["id"], "Тестовая выдача завершена. Сверьте баланс.")
            log(db, o["id"] + " · выдано полностью", "done")
