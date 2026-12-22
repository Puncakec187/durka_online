"""Live Telegram UI. Commands and callbacks are limited to the configured owner."""

import os
import re
import secrets
import time
from html import escape

import phone_setup
import services
from live import link_claim, now
from live_art import amount, dashboard
from live_market import LOTS, STAKES, draft
from tg_panel import private_owner

COMMANDS = {
    "menu": "Панель продавца",
    "farm": "Фарм кредитов",
    "phones": "Телефоны",
    "orders": "Заказы FunPay",
    "check": "Проверка готовности к выдаче",
    "lots": "Черновики лотов",
    "game": "Стол и баланс",
    "settings": "Настройки",
    "pause": "Остановить автоматизацию",
    "help": "Помощь",
}
SYNC_PAGES = {
    "sync": "menu",
    "sync.farm": "farm",
    "newphones": "newphones",
    "sync.newphones": "newphones",
}
STAGES = {
    "new": "оплачен",
    "nick": "ждём ник",
    "nick_ok": "проверка ника",
    "balance": "ждём баланс",
    "balance_ok": "проверка суммы",
    "progress": "часть выдана",
    "room": "ждём стол",
    "queue": "в очереди",
    "assigned": "телефон выбран",
    "play": "подключение",
    "receipt": "сверка суммы",
    "review": "нужна сверка",
    "archive": "архив",
}


def date(ts):
    return time.strftime("%d.%m %H:%M", time.localtime(ts)) if ts else "—"


def pairs(items, n=2):
    return [items[i : i + n] for i in range(0, len(items), n)]


def name_of(row):
    return "Телефон " + str(row["display_number"])


class Panel:
    def __init__(self, db):
        self.db = db
        self.owner = services.KEYS.get("TELEGRAM_OWNER", "")
        self.bot = services.KEYS.get("TELEGRAM_TOKEN", "").split(":")[0]
        self.session = secrets.token_hex(4)
        self.input = None
        self.query = ""
        self.started = now()
        self.installed = False
        self.actions = {}
        self.last_sync = 0
        self.rich_enabled = True
        self.refresh_panel = None
        self.setup_panel = None
        self.setup_retries = 0
        self.watch_pid = None

    def button(self, text, dest, style=None):
        data = "tf4:" + self.session + ":" + dest
        if len(data.encode()) > 64:
            raise ValueError("Слишком длинная команда")
        b = {"text": text, "callback_data": data}
        if style:
            b["style"] = style
        return b

    def confirm(self, text, dest, back):
        key = secrets.token_hex(6)
        self.actions = {key: (dest, now() + 60)}
        return (
            text,
            [
                [self.button("Подтвердить", "yes." + key, "danger")],
                [self.button("‹ Отмена", back)],
            ],
            None,
        )

    def off(self):
        with self.db.lock:
            self.db.halt = True
            for k in ("farm", "delivery", "chat"):
                self.db.set(k, False)
            phone_setup.pause_all(self.db)
            self.db.sql(
                "UPDATE phones SET guard=1,status='Ручная остановка' WHERE job NOT IN ('','onboard')"
            )
            for item in self.db.sql(
                "SELECT oid FROM orders WHERE state='paid' AND (stage IN ('assigned','play') OR pending=1)"
            ):
                self.db.review(item["oid"], "Остановлено владельцем. Сверьте заказ")
        self.actions.clear()
        self.db.log("Автоматизация остановлена владельцем")

    def render(self, route, notice=""):
        db = self.db
        cfg = db.config()
        b = self.button
        p = route.split(".")
        k = p[0]
        back = "menu"
        lines = []
        keys = []
        rich = None
        if k in ("menu", "farm"):
            d = db.summary()
            f = k == "farm"
            notes = [err for err in (d["fp_error"], d["vs_error"]) if err]
            if not f and not any(
                phone["online"]
                and phone["seen"]
                and now() - phone["seen"] < 100
                and (phone["balance"] or 0) >= LOTS[0] + cfg["reserve"]
                for phone in d["phones"]
            ):
                notes.append("Для выдачи нужно от 10 000 кр. сверх резерва.")
            notes = ["⚠️ " + s for s in notes]
            if f:
                minimum, maximum = amount(cfg["low"]), amount(cfg["high"])
                stake = minimum if cfg["low"] == cfg["high"] else f"{minimum}–{maximum}"
                notes.append(f"Свой открытый стол · {stake} кр. · 2 игрока · 36 карт")
                for phone in d["phones"][:12]:
                    if phone["guard"]:
                        state = phone["status"] or "нужна сверка"
                    elif not phone["online"]:
                        state = "нет связи"
                    elif phone["job"] == "onboard":
                        state = "настройка Google Play"
                    elif not phone["enabled"]:
                        state = "не выбран для игры"
                    elif (cfg["farm"] or phone["job"]) and phone["status"]:
                        state = phone["status"]
                    else:
                        continue
                    notes.append(f"{name_of(phone)} · {state[:82]}")
            if notice:
                notes.append(notice)

            def stamp(ts):
                return time.strftime("%H:%M", time.localtime(ts)) if ts else "—"

            footer = f"FunPay {stamp(d['sales'])}   ·   VSPhone {stamp(d['vs'])}"
            if not f:
                offers = d["offers"] if d["offers"] is not None else "—"
                footer = f"Лоты FunPay {offers}   ·   Черновики {len(LOTS)}\n" + footer
            body, rich = dashboard(d, f, notes=notes, footer=footer)
            if not f:
                keys = [
                    [
                        b(
                            "⏸ Выключить автовыдачу"
                            if cfg["delivery"]
                            else "▶ Включить автовыдачу",
                            "switch.delivery",
                            "danger" if cfg["delivery"] else "primary",
                        )
                    ],
                    [b("💵 Фарм кредитов", "farm", "success")],
                    [b("📱 Телефоны", "phones"), b("📦 Лоты", "lots")],
                    [b("📊 Заказы · " + str(d["pending"]), "orders")],
                    [b("🔎 Готовность к выдаче", "check")],
                    [b("⚙️ Настройки", "settings"), b("❓ Помощь", "help")],
                    [b("↻ Обновить", "sync")],
                ]
                if (
                    cfg["farm"]
                    or cfg["delivery"]
                    or cfg["chat"]
                    or any(q["job"] == "onboard" for q in d["phones"])
                ):
                    keys.append([b("⏹ Остановить всё", "pause", "danger")])
                return body, keys, rich
            keys = pairs(
                [
                    b("📱 " + name_of(q), "phone." + str(q["id"]))
                    for q in d["phones"][:12]
                ]
            )
            n = db.one("SELECT count(*) n FROM blocks")["n"]
            keys.extend(
                [
                    [
                        b(
                            "⏸ Выключить" if cfg["farm"] else "▶ Фарм",
                            "switch.farm",
                            "danger" if cfg["farm"] else "success",
                        ),
                        b("🎲 Ставки", "stakes.low"),
                    ],
                    [
                        b(
                            "🛑 Стоп по балансу · "
                            + (
                                amount(cfg["reserve"]) if cfg["reserve"] else "выключен"
                            ),
                            "edit.reserve",
                        )
                    ],
                    [b(f"🚫 С кем не играть · {n}", "blocks.0")],
                    [b("◀ Назад", "menu"), b("↻ Обновить", "sync.farm")],
                ]
            )
            return body, keys, rich
        elif k in ("phones", "players", "control", "newphones"):
            adding = k == "newphones"
            devices = phone_setup.candidates(db) if adding else db.summary()["phones"]
            page_route = "newphones" if adding else "phones"
            last = max(0, (len(devices) - 1) // 10)
            page = min(last, max(0, int(p[1]))) if len(p) > 1 else 0
            visible = devices[page * 10 : page * 10 + 10]
            if adding:
                back = "phones"
                lines = [
                    "<b>➕ Новый телефон · Google Play</b>",
                    "Выберите свободный телефон в сети. Доступны только уже арендованные устройства.",
                ]
                if db.info["vs_error"]:
                    lines.append("⚠️ " + escape(db.info["vs_error"]))
                elif not devices:
                    lines.append(
                        "Новых телефонов пока нет. Если телефон загружается, обновите список через минуту."
                    )
                keys = [
                    [b(f"{name_of(q)} · {q['suffix']}", f"onboard.{q['id']}")]
                    for q in visible
                ]
            else:
                lines = [
                    "<b>📱 Телефоны VSPhone</b>",
                    "Выберите устройство для автоматизации.",
                ]
                for q in visible:
                    status = "⚠️" if q["guard"] else "✓" if q["enabled"] else "пауза"
                    if q["job"] == "onboard":
                        status = "настройка Google Play"
                    lines.append(
                        ("🟢 " if q["online"] else "⚪ ")
                        + name_of(q)
                        + " · "
                        + escape(q["suffix"] or "")
                        + "   "
                        + amount(q["balance"])
                        + " кр.   "
                        + status
                    )
                if not devices:
                    lines.append("Нет устройств или ещё идёт проверка.")
                keys = pairs([b(name_of(q), "phone." + str(q["id"])) for q in visible])
            if last:
                nav = []
                if page:
                    nav.append(b("‹ Предыдущие", f"{page_route}.{page - 1}"))
                if page < last:
                    nav.append(b("Следующие ›", f"{page_route}.{page + 1}"))
                keys.append(nav)
            if adding:
                keys.append([b("↻ Обновить список VSPhone", "sync.newphones")])
            else:
                keys.append([b("➕ Настроить новый телефон", "newphones", "primary")])
                keys.append([b("↻ Синхронизация", "sync")])
        elif k == "phone":
            with db.lock:
                q = db.phone(int(p[1]))
                if q and q["job"] == "onboard":
                    progress = phone_setup.view(db, q["id"])
                    if progress:
                        return self.setup_view(q, progress, notice)
            if not q:
                return self.render("phones")
            back = "phones"
            lines = [
                f"<b>📱 {name_of(q)} · {escape(q['suffix'])}</b>",
                "🟢 На связи" if q["online"] else "⚪ Нет связи",
                "Аренда до " + escape(q["expires"] or "—"),
                "Последний баланс   "
                + amount(q["balance"])
                + " кр.   ·   "
                + date(q["seen"]),
                "Ник для выдачи   " + escape(q["nick"] or "не задан"),
                escape(q["status"] or ""),
            ]
            label = "Отключить" if q["enabled"] else "Использовать"
            keys = [
                [b(label, "device." + p[1], "danger" if q["enabled"] else "success")],
                [
                    b("🃏 Прочитать экран", "read." + p[1]),
                    b("Изменить ник", "edit.nick." + p[1]),
                ],
            ]
            if db.reset_token(q):
                keys.append([b("Сверил, снять паузу", "reset." + p[1])])
            if not q["online"]:
                reason = db.removal_block(q)
                if reason:
                    lines.append("Удаление недоступно. " + reason)
                else:
                    keys.append([b("🗑 Удалить из Трефы", "remove." + p[1], "danger")])
        elif k == "lots":
            opts = db.sql("SELECT * FROM drafts ORDER BY amount")
            lines = [
                "<b>📦 Лоты  ·  Локальные черновики</b>",
                "",
                "Отметьте нужные номиналы. Галочка означает выбор в черновике. Публикация на FunPay отключена.",
                "Цена указана до комиссии площадки. Все суммы меняются вместе с ценой за миллион.",
            ]
            keys = pairs(
                [
                    b(
                        ("✓ " if item["selected"] else "🃏 ") + amount(item["amount"]),
                        "lot." + str(item["amount"]),
                        "primary" if item["selected"] else None,
                    )
                    for item in opts
                ]
            )
            keys.extend(
                [
                    [b("💰 Цена за 1 КК · " + str(cfg["rate"]) + " ₽", "edit.rate")],
                    [
                        b("✏️ Название", "edit.title"),
                        b("📝 Описание", "edit.description"),
                    ],
                ]
            )
        elif k == "lot":
            back = "lots"
            n = int(p[1])
            lot = draft(n, cfg)
            selected = db.one("SELECT selected FROM drafts WHERE amount=?", (n,))[
                "selected"
            ]
            lines = [
                f"<b>Черновик   ·   {amount(n)}   ·   {lot['price']} ₽</b>",
                escape(lot["fields[quantity]"]),
                "",
                escape(lot["fields[summary][ru]"]),
                "",
                escape(lot["fields[desc][ru]"]),
                "",
                "<i>На FunPay не опубликован.</i>",
            ]
            keys = [
                [
                    b(
                        "Снять отметку" if selected else "Выбрать черновик",
                        "pick." + str(n),
                        "primary",
                    )
                ]
            ]
        elif k == "stakes":
            side = p[1]
            back = "farm"
            lines = [
                "<b>🎲 Ставки фарма</b>",
                f"От {amount(cfg['low'])} до {amount(cfg['high'])} кредитов.",
                "Телефон сам создаёт открытый стол на двоих с колодой из 36 карт.",
                "Если ставка в игре подходит, бот оставит её. Иначе попробует выставить нижнюю границу. После ставки должен остаться резерв.",
            ]
            keys = [
                [
                    b(
                        "⬇ От " + amount(cfg["low"]),
                        "stakes.low",
                        "success" if side == "low" else None,
                    ),
                    b(
                        "⬆ До " + amount(cfg["high"]),
                        "stakes.high",
                        "success" if side == "high" else None,
                    ),
                ]
            ]
            keys += pairs(
                [
                    b(
                        ("✓ " if cfg[side] == n else "") + amount(n),
                        f"stake.{side}.{n}",
                        "success" if cfg[side] == n else None,
                    )
                    for n in STAKES
                ],
                3,
            )
        elif k == "blocks":
            back = "farm"
            idx = int(p[1]) if len(p) > 1 else 0
            rows = db.sql(
                "SELECT * FROM blocks ORDER BY added DESC,id DESC LIMIT 9 OFFSET ?",
                (idx * 8,),
            )
            lines = [
                "<b>🚫 С кем не играть</b>",
                "Общий список для всех телефонов. Можно указать начало ника с многоточием, например Игрок… Своих бот проверяет отдельно. Автодобавление действует, когда поражений больше, чем побед.",
            ]
            for r in rows[:8]:
                lines.append(
                    f"{escape(r['nick'])}   ·   {date(r['added'])}   ·   {r['source']}"
                )
            keys = pairs(
                [b("Убрать " + r["nick"], "unblock." + str(r["id"])) for r in rows[:8]]
            )
            if idx:
                keys.append([b("‹ Ранее", f"blocks.{idx - 1}")])
            if len(rows) > 8:
                keys.append([b("Дальше ›", f"blocks.{idx + 1}")])
            keys += [
                [b("Добавить ник", "edit.block")],
                [
                    b(
                        "Автодобавление · " + ("вкл" if cfg["auto_block"] else "выкл"),
                        "switch.auto_block",
                    )
                ],
                [b(f"Поражений · {cfg['losses']}", "edit.losses")],
            ]
        elif k == "orders":
            tab = p[1] if len(p) > 1 else "all"
            idx = int(p[2]) if len(p) > 2 else 0
            where = {
                "all": "1",
                "active": "state='paid'",
                "history": "state!='paid'",
                "review": "stage='review' AND state='paid'",
                "find": "instr(lower(buyer),lower(?))>0",
            }[tab]
            params = (self.query, idx * 5) if tab == "find" else (idx * 5,)
            rows = db.sql(
                "SELECT rowid,* FROM orders WHERE "
                + where
                + " ORDER BY ts DESC LIMIT 6 OFFSET ?",
                params,
            )
            d = db.summary()
            lines = [
                "<b>📊 Заказы   ·   Дурак Онлайн</b>",
                f"В работе {d['pending']}   ·   Нужна сверка {d['review']}",
                "Синхронизация   " + date(d["sales"]),
            ]
            if d["fp_error"] or d["partial"]:
                lines.append("⚠️ Сводка неполная")
            if not rows:
                lines.append("В этом разделе пока нет заказов.")
            buttons = []
            for i, r in enumerate(rows[:5], 1):
                state = (
                    STAGES[r["stage"]]
                    if r["state"] == "paid"
                    else {"refund": "возврат", "closed": "закрыт"}.get(
                        r["state"], "проверить"
                    )
                )
                lines.append(
                    f"{i}. {escape(r['buyer'][:20])}   ·   {amount(r['amount'])}   ·   {state}"
                )
                buttons.append(b(f"{i}  {r['buyer'][:18]}", "order." + str(r["rowid"])))
            keys = pairs(buttons)
            if idx:
                keys.append([b("‹ Ранее", f"orders.{tab}.{idx - 1}")])
            if len(rows) > 5:
                keys.append([b("Дальше ›", f"orders.{tab}.{idx + 1}")])
            keys.extend(
                [
                    [
                        b("⏳ В работе", "orders.active"),
                        b("⚠️ Ждут тебя", "orders.review"),
                    ],
                    [b("🔎 Найти покупателя", "edit.find")],
                    [b("📜 История", "orders.history")],
                ]
            )
        elif k == "order":
            back = "orders"
            r = db.one("SELECT * FROM orders WHERE rowid=?", (int(p[1]),))
            if not r:
                return self.render("orders")
            lines = [
                f"<b>Заказ #{escape(r['oid'])}</b>",
                escape(r["buyer"]),
                date(r["ts"]),
                amount(r["amount"]) + " кредитов",
                "FunPay   " + r["state"],
                STAGES[r["stage"]],
                "Подтверждено   " + amount(r["verified"]),
                escape(r["note"]),
            ]
            keys = [
                [
                    {
                        "text": "Открыть на FunPay",
                        "url": "https://funpay.com/orders/" + r["oid"] + "/",
                    }
                ]
            ]
        elif k == "check":
            issues, details = db.readiness()
            lines = [
                "<b>🔎 Проверка перед выдачей</b>",
                "Способ   ·   "
                + ("приглашение" if cfg["mode"] == "invite" else "стол покупателя"),
                "Минимум   ·   10 000 кр.  +  резерв " + amount(cfg["reserve"]),
                "Комиссия игры в минимум не входит.",
                "",
                *["⚠️ " + s for s in issues],
                *details[:15],
            ]
            if db.info["offers"] == 0:
                lines.append("\nОпубликованных лотов нет. Черновики хранятся на ПК.")
            lines.append("\nПроверка не запускает партию и не подтверждает зачисление.")
            keys = [
                [b("📱 Телефоны", "phones"), b("⚙️ Настройки", "settings")],
                [b("↻ Проверить снова", "check")],
            ]
        elif k == "settings":
            lines = [
                "<b>⚙️ Настройки</b>",
                "Владелец управляет через личный чат. При перезапуске расходные действия и сообщения покупателям ставятся на паузу.",
                "Сервер   " + escape(cfg["server"] or "не указан"),
                "Автодиалог   " + ("включён" if cfg["chat"] else "выключен"),
            ]
            keys = [
                [
                    b(
                        "Стол · "
                        + ("приглашение" if cfg["mode"] == "invite" else "покупателя"),
                        "mode",
                    )
                ],
                [b("Сервер в игре", "edit.server"), b("Диалоги FunPay", "switch.chat")],
                [b("Подключения", "services"), b("Журнал", "logs")],
                [b("Остановить всё", "pause", "danger")],
            ]
        elif k == "logs":
            lines = ["<b>Журнал</b>"] + [
                date(x["ts"]) + "  " + escape(x["note"])
                for x in db.sql("SELECT * FROM logs ORDER BY id DESC LIMIT 6")
            ]
            back = "settings"
        elif k == "services":
            lines = [
                "<b>🔌 Подключения</b>",
                "Telegram   ·   на связи",
                "VSPhone   ·   " + (db.info["vs_error"] or date(db.info["vs"])),
                "FunPay   ·   " + (db.info["fp_error"] or date(db.info["sales"])),
                "Ключи меняются на ПК в Keys.cmd.",
            ]
            keys = [[b("Обновить", "sync")]]
        elif k == "game":
            return (
                self.render("phones")
                if len(db.refs) != 1
                else self.read(next(iter(db.refs)))
            )
        elif k == "read":
            return self.read(int(p[1]))
        elif k == "help":
            lines = [
                "<b>Трефа · Помощь</b>",
                "📱 В «Телефонах» нажмите «Настроить новый телефон». Вводите пароль и коды Google только на самом телефоне в VSPhone. После проверки профиля укажите ник для выдачи.",
                "🎲 Для фарма телефон сам создаёт открытый стол. Задайте диапазон и резерв. Для точной ставки укажите одно число в обоих полях.",
                "📦 Лоты сохранены на ПК. Текущая версия их не публикует.",
                "🧾 В настройках выберите способ выдачи. Заказы с неясным результатом требуют сверки.",
                "⏹ /pause останавливает автоматизацию. Боты и передача кредитов за столом запрещены правилами игры. Возможна потеря аккаунта.",
            ]
        else:
            return self.render("menu")
        if notice:
            lines.append("\n" + escape(notice))
        keys.append([b("◀ Назад", back)])
        return "\n".join(lines), keys, rich

    def setup_view(self, phone, progress, notice):
        token, text, waiting = progress
        pid = phone["id"]
        lines = [
            f"<b>📱 {name_of(phone)} · {escape(phone['suffix'])}</b>",
            "<b>Настройка через Google Play</b>\n",
            escape(text),
        ]
        keys = []
        if waiting:
            lines.append("\nПароль и коды вводите только в VSPhone.")
            keys.append(
                [self.button("▶ Продолжить", f"resume.{pid}.{token}", "success")]
            )
        if notice:
            lines.append("\n" + escape(notice))
        keys.extend(
            [
                [self.button("↻ Обновить", f"phone.{pid}")],
                [self.button("Отменить настройку", f"cancel.{pid}.{token}", "danger")],
                [self.button("◀ Назад", "phones")],
            ]
        )
        self.watch_pid = pid
        return "\n".join(lines), keys, None

    def read(self, pid):
        p = self.db.phone(pid)
        if not p:
            return self.render("phones")
        if p["job"] == "onboard":
            return self.render(f"phone.{pid}")
        import live_phone

        try:
            report = live_phone.inspect_phone(self.db, pid)
        except Exception:  # noqa: BLE001 - avoid exposing device errors
            report = "Телефон занят или недоступен."
        return (
            "<b>" + name_of(p) + "</b>\n" + escape(report),
            [
                [
                    self.button("↻ Обновить", f"read.{pid}"),
                    self.button("‹ Назад", "phones"),
                ]
            ],
            None,
        )

    def change(self, route):
        db = self.db
        cfg = db.config()
        p = route.split(".")
        k = p[0]
        if k == "yes":
            dest, when = self.actions.pop(p[1], ("", 0))
            if when < now():
                return self.render("menu", "Подтверждение устарело.")
            if dest.startswith("onboard."):
                _, pid, expected_key = dest.split(".", 2)
                reason = phone_setup.start(db, int(pid), expected_key)
                return self.render("newphones" if reason else f"phone.{pid}", reason)
            if dest.startswith("remove."):
                _, pid, expected_key = dest.split(".", 2)
                reason = db.remove_phone(int(pid), expected_key)
                return self.render(
                    "phones",
                    reason or "Устройство удалено из Трефы. История сохранена.",
                )
            if dest.startswith("reset."):
                _, pid, token = dest.split(".")
                return self.render("phones", db.reset_guard(int(pid), token))
            key = dest
            if key not in ("farm", "chat", "delivery"):
                return self.render("menu")
            if key == "delivery":
                if db.readiness()[0]:
                    return self.render("check")
                db.set("chat", True)
            db.halt = False
            db.set(key, True)
            db.log(
                {
                    "farm": "Фарм включён",
                    "chat": "Автодиалог включён",
                    "delivery": "Обработка выдачи включена",
                }[key]
            )
            return self.render("farm" if key == "farm" else "menu")
        self.actions.clear()
        if k == "pause":
            self.off()
            return self.render("menu", "Остановлено. Проверьте уже начатые партии.")
        if route in SYNC_PAGES:
            if now() - self.last_sync > 12:
                db.refresh.set()
                self.last_sync = now()
            return self.render(SYNC_PAGES[route])
        if k == "onboard":
            pid = int(p[1])
            q = next((q for q in phone_setup.candidates(db) if q["id"] == pid), None)
            if not q:
                return self.render("newphones", "Телефон уже недоступен для настройки.")
            return self.confirm(
                f"<b>Настроить {name_of(q)} · {escape(q['suffix'])}?</b>\n\n"
                "Трефа проверит Google Play, установит «Дурак Онлайн», откроет игру и проверит профиль. "
                "Если Google запросит вход или подтверждение, завершите его в VSPhone. "
                "Пароль и коды в Telegram не отправляйте.\n\n"
                "Аренда не изменится. Фарм и выдача на этом телефоне останутся выключены.",
                f"onboard.{pid}.{q['key']}",
                "newphones",
            )
        if k in ("resume", "cancel"):
            _, pid, token = p
            action = phone_setup.resume if k == "resume" else phone_setup.cancel
            return self.render(f"phone.{pid}", action(db, int(pid), token))
        if k == "switch":
            key = p[1]
            if key == "auto_block":
                db.set(key, not cfg[key])
                return self.render("blocks")
            if key not in ("farm", "delivery", "chat"):
                raise ValueError()
            if cfg[key]:
                db.set(key, False)
                if key == "farm":
                    db.sql(
                        "UPDATE phones SET status='Фарм на паузе' WHERE enabled=1 AND guard=0 AND job=''"
                    )
                if key == "chat":
                    db.set("delivery", False)
                return self.render("farm" if key == "farm" else "menu")
            if key == "farm" and not any(
                not q["guard"] or link_claim(q)
                for q in db.sql("SELECT * FROM phones WHERE online=1 AND enabled=1")
            ):
                return self.render(
                    "phones", "Сначала включите хотя бы один доступный телефон."
                )
            if key == "delivery" and db.readiness()[0]:
                return self.render("check")
            msg = {
                "farm": f"Телефоны будут сами создавать открытые столы на двоих и играть до остановки фарма. Ставки {cfg['low']}–{cfg['high']}, резерв {cfg['reserve']}. Партии и проигрыши реальные. Лимит общего расхода не задан.",
                "chat": "Бот будет писать покупателям по реальным оплаченным заказам этой категории.",
                "delivery": "Бот начнёт писать покупателям и подключать выбранные телефоны к оплаченным заказам. Неподтверждённое зачисление потребует сверки.",
            }[key]
            if key != "chat":
                msg += " Игра запрещает автоматизацию и намеренный проигрыш. Возможна блокировка."
            return self.confirm(escape(msg), key, "menu")
        if k == "mode":
            if cfg["chat"]:
                raise ValueError("Сначала отключите диалоги.")
            db.set("mode", "private" if cfg["mode"] == "invite" else "invite")
            return self.render("settings", "Способ применяется к новым заказам.")
        if k == "pick":
            db.sql("UPDATE drafts SET selected=1-selected WHERE amount=?", (int(p[1]),))
            return self.render("lots")
        if k == "remove":
            phone = db.phone(int(p[1]))
            reason = db.removal_block(phone)
            if reason:
                return self.render("phones", reason)
            return self.confirm(
                f"<b>Удалить {name_of(phone)} · {escape(phone['suffix'] or '')} из Трефы?</b>\n\n"
                "Ник и последний баланс будут удалены. История партий и заказов сохранится. "
                "Аренда VSPhone останется без изменений. Если телефон вернётся в сеть, он появится в списке отключённым.",
                f"remove.{phone['id']}.{phone['key']}",
                f"phone.{phone['id']}",
            )
        if k == "device":
            pid = int(p[1])
            if cfg["farm"] or cfg["delivery"]:
                raise ValueError("Сначала поставьте режимы на паузу.")
            db.sql(
                "UPDATE phones SET enabled=1-enabled WHERE id=? AND guard=0 AND job=''",
                (pid,),
            )
            return self.render("phone." + p[1])
        if k == "reset":
            pid = int(p[1])
            token = db.reset_token(db.phone(pid))
            if not token:
                return self.render("phones", "Телефон занят или задание изменилось.")
            return self.confirm(
                "Убедитесь, что партия завершена. Телефон будет отключён. "
                "Если баланс не подтверждён, данные начатой партии останутся для сверки.",
                f"reset.{pid}.{token}",
                "phones",
            )
        if k == "stake":
            side, n = p[1], int(p[2])
            if cfg["farm"]:
                return self.render("farm", "Сначала выключите фарм.")
            if side not in ("low", "high") or n not in STAKES:
                raise ValueError()
            if side == "low" and n > cfg["high"] or side == "high" and n < cfg["low"]:
                db.set("high" if side == "low" else "low", n)
            db.set(side, n)
            return self.render("stakes." + side)
        if k == "unblock":
            db.sql("DELETE FROM blocks WHERE id=?", (int(p[1]),))
            return self.render("blocks")
        if k == "edit":
            if p[1] == "nick" and db.phone(int(p[2])).get("job") == "onboard":
                return self.render(f"phone.{p[2]}")
            text = {
                "rate": "Цена за миллион в целых рублях",
                "reserve": "Остаток в кредитах. 0 отключает ограничение",
                "losses": "Порог поражений от 1 до 100",
                "title": "Название. Подстановка {amount} добавит номинал",
                "description": "Описание с подстановкой {amount}",
                "server": "Имя сервера в игре",
                "nick": "Ваш точный игровой ник",
                "block": "Полный ник или видимое начало с многоточием, например Игрок…",
                "find": "Имя покупателя",
            }[p[1]]
            self.input = (p, now() + 180)
            return (
                text + ". Отправьте одним сообщением.",
                [[self.button("Отмена", "menu")]],
                None,
            )
        return self.render(route)

    def set_text(self, value):
        parts, deadline = self.input
        self.input = None
        key = parts[1]
        db = self.db
        if deadline < now() or not value or len(value) > 450 or "\x00" in value:
            raise ValueError()
        if key in ("rate", "reserve", "losses"):
            limit = {"rate": 100000, "reserve": 1000000000, "losses": 100}[key]
            value = int(value.replace(" ", ""))
            if not (0 if key == "reserve" else 1) <= value <= limit:
                raise ValueError()
        elif key in ("block", "nick", "server", "find"):
            pattern = r"[\w .-]{1,28}…?" if key == "block" else r"[\w .-]{1,28}"
            if not re.fullmatch(pattern, value):
                raise ValueError()
            if key == "nick":
                db.sql(
                    "UPDATE phones SET nick=? WHERE id=? AND job=''",
                    (value, int(parts[2])),
                )
                return self.render("phone." + parts[2])
            if key == "block":
                db.block(value, "ты")
                return self.render("blocks")
            if key == "find":
                self.query = value
                return self.render("orders.find")
        elif key == "title" and len(value) > 90:
            raise ValueError()
        db.set(key, value)
        return self.render(
            {"reserve": "farm", "losses": "blocks", "server": "settings"}.get(
                key, "lots"
            )
        )

    def deliver(self, view, old=None):
        body, keys, rich = view
        params = {"chat_id": self.owner, "reply_markup": {"inline_keyboard": keys}}
        edit = bool(old and not old.get("photo"))
        if edit:
            params["message_id"] = old["message_id"]
        try:
            if rich and self.rich_enabled:
                try:
                    return services.tg_call(
                        "editMessageText" if edit else "sendRichMessage",
                        {
                            **params,
                            "rich_message": {
                                "html": rich,
                                "skip_entity_detection": True,
                            },
                        },
                    )
                except services.UnchangedMessage:
                    return
                except services.ExternalError as exc:
                    # Only a definitive rejection is safe to retry as plain text.
                    if not str(exc).endswith(("HTTP 400", "HTTP 404")):
                        raise
                    self.rich_enabled = False
            return services.tg_call(
                "editMessageText" if edit else "sendMessage",
                {
                    **params,
                    "text": body,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                },
            )
        except services.UnchangedMessage:
            return

    def show(self, view, old=None):
        sent = self.deliver(view, old)
        self.setup_retries = 0
        self.setup_panel = None
        if self.watch_pid is not None:
            message_id = (old or sent or {}).get("message_id")
            if message_id:
                self.setup_panel = (message_id, self.watch_pid, view)
            self.watch_pid = None

    def finish_refresh(self):
        if self.setup_panel:
            message_id, pid, previous = self.setup_panel
            self.watch_pid = None
            view = self.render(f"phone.{pid}")
            if view != previous:
                try:
                    self.show(view, {"message_id": message_id})
                except services.ExternalError:
                    self.setup_retries += 1
                    if self.setup_retries >= 3:
                        self.setup_panel = None
                    self.watch_pid = None
            return
        if not self.refresh_panel:
            return
        message_id, route, start = self.refresh_panel
        fields = (("vs", "vs_error"), ("sales", "fp_error"))
        if now() - start < 15 and any(
            self.db.info[field] < start and not self.db.info[error]
            for field, error in fields
            if route != "newphones" or field == "vs"
        ):
            return
        self.refresh_panel = None
        self.deliver(self.render(route), {"message_id": message_id})

    def update(self, u):
        query = u.get("callback_query")
        msg = (query or u).get("message", {})
        if not private_owner(
            (query or msg).get("from", {}), msg.get("chat", {}), self.owner
        ):
            return
        if query:
            if str(msg.get("from", {}).get("id")) != self.bot or not msg.get(
                "message_id"
            ):
                return
            prefix = "tf4:" + self.session + ":"
            route = query.get("data", "")
            good = route.startswith(prefix) and len(route.encode()) <= 64
            # An old setup message may refresh its own card after a restart.
            # Never execute its old resume/cancel token.
            if not good and not msg.get("photo"):
                old_setup = re.fullmatch(
                    r"tf4:[0-9a-f]{8}:(?:resume|cancel)\.([1-9][0-9]{0,17})\.[0-9a-f]{12}",
                    route,
                )
                old_card = re.fullmatch(
                    r"tf4:[0-9a-f]{8}:phone\.([1-9][0-9]{0,17})", route
                )
                previous = old_setup or old_card
                if previous and self.db.phone(int(previous[1])):
                    route = prefix + "phone." + previous[1]
                    good = True
            # A previous dashboard may reopen a read-only page after a restart.
            # Never carry a switch, a confirmation or a device command across sessions.
            if not good and msg.get("rich_message"):
                old = re.fullmatch(
                    r"tf4:[0-9a-f]{8}:(menu|farm|phones|lots|orders|check|settings|help|sync|sync\.farm)",
                    route,
                )
                if old:
                    name = old[1]
                    route = prefix + {"sync": "menu", "sync.farm": "farm"}.get(
                        name, name
                    )
                    good = True
            legacy = msg.get("photo") and re.fullmatch(
                r"tf4:[0-9a-f]{8}:.{1,51}", route
            )
            try:
                services.tg_call(
                    "answerCallbackQuery",
                    {
                        "callback_query_id": query["id"],
                        "text": "Открываю текстовое меню"
                        if legacy
                        else "Обновляю…"
                        if good
                        else "Откройте /menu заново",
                    },
                )
            except services.ExternalError:
                pass
            if legacy:
                # Never replay an action, especially a switch, from an old photo.
                self.actions.clear()
                self.input = self.refresh_panel = None
                self.setup_panel = self.watch_pid = None
                self.deliver(self.render("menu"))
                try:
                    services.tg_call(
                        "editMessageReplyMarkup",
                        {
                            "chat_id": self.owner,
                            "message_id": msg["message_id"],
                            "reply_markup": {"inline_keyboard": []},
                        },
                    )
                except services.ExternalError:
                    pass
                return
            if not good:
                return
            self.input = self.refresh_panel = None
            self.setup_panel = self.watch_pid = None
            dest = route[len(prefix) :]
            start = now()
            previous_sync = self.last_sync
            try:
                view = self.change(dest)
            except (ValueError, KeyError, IndexError):
                view = self.render(
                    "menu", "Проверьте параметры и состояние автоматизации."
                )
            self.show(view, msg)
            if dest in SYNC_PAGES and previous_sync != self.last_sync:
                self.refresh_panel = (
                    msg["message_id"],
                    SYNC_PAGES[dest],
                    start,
                )
            return
        if msg.get("date", 0) < self.started or now() - msg["date"] > 90:
            return
        text = msg.get("text", "").strip()
        if not text:
            return
        self.refresh_panel = None
        self.setup_panel = self.watch_pid = None
        self.actions.clear()
        try:
            if self.input and not text.startswith("/"):
                view = self.set_text(text)
            else:
                self.input = None
                cmd = text.split()[0].split("@")[0].lower()
                route = (
                    cmd[1:] if cmd.startswith("/") and cmd[1:] in COMMANDS else "menu"
                )
                view = self.change(route)
        except (ValueError, KeyError, IndexError):
            view = self.render(
                "menu", "Не удалось применить значение. Выберите настройку ещё раз."
            )
        self.show(view)
        if not self.installed:
            services.tg_call(
                "setMyCommands",
                {
                    "scope": {"type": "chat", "chat_id": self.owner},
                    "commands": [
                        {"command": k, "description": v} for k, v in COMMANDS.items()
                    ],
                },
            )
            self.installed = True


def poll(db, stop, health):
    ui = Panel(db)
    offset = -1
    # Opt in for this process only. Ordinary restarts never post a menu.
    open_menu = os.environ.pop("TREFA_OPEN_MENU_ONCE", "") == "1"
    while not stop.is_set():
        health["live"] = db.summary()
        try:
            updates = services.tg_call(
                "getUpdates",
                {
                    "offset": offset,
                    "timeout": 4,
                    "allowed_updates": ["message", "callback_query"],
                },
            )
            health["tg"] = "На связи"
            for item in updates:
                offset = item["update_id"] + 1
                ui.update(item)
            ui.finish_refresh()
            if (
                open_menu
                and not stop.is_set()
                and (
                    (
                        db.info["vs"]
                        and db.info["sales"]
                        and db.info["offers"] is not None
                    )
                    or now() - ui.started >= 25
                )
            ):
                open_menu = False
                health["menu_once"] = "unconfirmed"
                sent = ui.deliver(ui.render("menu"))
                if (
                    sent
                    and sent.get("message_id")
                    and sent.get("reply_markup", {}).get("inline_keyboard")
                ):
                    health["menu_rows"] = len(sent["reply_markup"]["inline_keyboard"])
                    if sent.get("rich_message"):
                        health["menu_once"] = "tables"
                        health["menu_tables"] = sum(
                            block.get("type") == "table"
                            for block in sent["rich_message"].get("blocks", [])
                        )
                    elif sent.get("text"):
                        health["menu_once"] = "text"
            if db.notifications:
                note = db.notifications[0]
                services.tg_call(
                    "sendMessage", {"chat_id": ui.owner, "text": "♣ Трефа · " + note}
                )
                db.notifications.pop(0)
        except Exception as exc:  # noqa: BLE001 - keep polling and log only the error type
            health["tg"] = "Ошибка связи или меню"
            db.log("Telegram · " + type(exc).__name__)
            stop.wait(7)
