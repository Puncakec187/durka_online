"""Telegram views and owner-only navigation. No network or credential access here."""

import re
import secrets
import time
from html import escape

COMMANDS = {
    "menu": "Главная панель",
    "orders": "Очередь и история выдачи",
    "players": "Балансы и результаты партий",
    "game": "Стол, карты и баланс на VSPhone",
    "lots": "Лоты и цены",
    "control": "Настройки симуляции",
    "services": "Проверить подключения",
    "help": "Как пользоваться ботом",
}
LABELS = {"running": "Симуляция", "farming": "Автофарм", "delivery": "Автовыдача"}


def number(n):
    return f"{n:,}".replace(",", " ")


def money(kopecks):
    whole, part = divmod(kopecks, 100)
    return number(whole) + (f",{part:02}" if part else "") + " ₽"


def button(text, route, style=None):
    item = {"text": text, "callback_data": "tf:" + route}
    if style:
        item["style"] = style
    return item


def card(lines, keyboard):
    return {
        "text": "\n".join(lines),
        "parse_mode": "HTML",
        "reply_markup": {"inline_keyboard": keyboard},
        "link_preview_options": {"is_disabled": True},
    }


def footer(route):
    return [button("‹ Главная", "menu", "primary"), button("↻ Обновить", route)]


def private_owner(sender, chat, owner):
    return (
        chat.get("type") == "private"
        and str(chat.get("id")) == owner
        and str(sender.get("id")) == owner
    )


def command_route(store, msg, owner):
    if not private_owner(msg.get("from", {}), msg.get("chat", {}), owner):
        return None
    text = msg.get("text", "").strip().lower()
    cmd = text.split()[0].split("@")[0] if text else ""
    if cmd in ("/pause", "/run"):
        store.control("running", {"enabled": cmd == "/run"})
    if cmd.startswith("/") and cmd[1:] in COMMANDS:
        return cmd[1:]
    return "menu"


def orders(s, route):
    _, mode, index = route.split(".")
    current = mode == "active"
    records = [o for o in s["orders"] if not current or o["status"] not in ("done", "cancelled")]
    pages = max(1, (len(records) + 3) // 4)
    page = min(int(index), pages - 1)
    stats = s["stats"]
    lines = [
        "🧾 <b>Заказы</b>  ·  Симуляция",
        f"В работе <b>{stats['pending']}</b>   ·   Завершено <b>{stats['closed']}</b>",
    ]
    if not records:
        lines += [
            "",
            "Очередь пуста." if current else "Пока нет тестовых заказов.",
            "Тестовый заказ можно создать в панели на ПК.",
        ]
    for o in records[page * 4 : page * 4 + 4]:
        pct = o["delivered"] * 100 // o["amount"]
        fill = pct // 10
        progress = "▰" * fill + "▱" * (10 - fill)
        name = escape(o["id"] if len(o["id"]) <= 17 else o["id"][:8] + "…" + o["id"][-6:])
        lines += [
            "",
            f"<code>{name}</code>  ·  <b>{escape(s['labels'][o['status']])}</b>",
            f"{number(o['delivered'])} из {number(o['amount'])} кр.",
            f"<code>{progress}</code>  {pct}%",
        ]
    if not current and stats["total"] > len(records):
        lines += ["", f"<i>Показаны {len(records)} заказов, активные идут первыми.</i>"]
    keyboard = [
        [
            button("Активные", "orders.active.0", "primary" if current else None),
            button("Все заказы", "orders.all.0", None if current else "primary"),
        ]
    ]
    if pages > 1:
        lines += ["", f"<i>Страница {page + 1} из {pages}</i>"]
        row = []
        if page:
            row.append(button("‹ Назад", f"orders.{mode}.{page - 1}"))
        if page + 1 < pages:
            row.append(button("Далее ›", f"orders.{mode}.{page + 1}"))
        keyboard.append(row)
    keyboard.append(footer(f"orders.{mode}.{page}"))
    return card(lines, keyboard)


class Panel:
    def __init__(self, store, configured, check):
        self.store = store
        self.configured = configured
        self.check = check
        self.session = secrets.token_hex(5)
        self.results = {}

    def action(self, key, enabled, dest):
        return f"set.{key}.{int(enabled)}.{dest}.{self.session}"

    def running(self, active, dest):
        return button(
            "⏸  Поставить на паузу" if active else "▶  Запустить симуляцию",
            self.action("running", not active, dest),
            "danger" if active else "success",
        )

    def resolve(self, route):
        """Only explicit targets, never relative toggles or arbitrary store operations."""
        if route in COMMANDS or re.fullmatch(r"orders\.(active|all)\.[0-9]{1,2}", route):
            return route, ""
        if route.startswith("check."):
            if route == f"check.game.{self.session}" and self.configured.get("vs"):
                return route, "Проверяю экран телефона…"
            if route in (f"check.vs.{self.session}", f"check.funpay.{self.session}"):
                key = route.split(".")[1]
                if self.configured.get(key):
                    return route, "Проверяю подключение…"
            return "services", "Откройте проверку заново"
        m = re.fullmatch(
            r"set\.(running|delivery|farming)\.([01])\.(menu|control)\.([a-f0-9]{10})", route
        )
        if m and m[4] == self.session:
            key, enabled = m[1], m[2] == "1"
            if bool(self.store.snapshot()["settings"][key]) != enabled:
                self.store.control(key, {"enabled": enabled})
            return m[3], LABELS[key] + (" · вкл." if enabled else " · выкл.")
        return "menu", "Меню обновлено. Выберите действие ещё раз."

    def connections(self, route):
        if route in (f"check.vs.{self.session}", f"check.funpay.{self.session}"):
            key = route.split(".")[1]
            last = self.results.get(key)
            if not last or time.monotonic() - last[0] >= 10:
                result = self.check(key)
                self.results[key] = (time.monotonic(), time.strftime("%H:%M:%S"), result)
        lines = ["🔌 <b>Подключения</b>", "", "🟢 <b>Telegram</b>  ·  на связи"]
        keyboard = []
        for key, title in (("vs", "VSPhone"), ("funpay", "FunPay")):
            lines.append("")
            if not self.configured.get(key):
                lines.append(f"<b>{title}</b>  ·  нет ключей")
                continue
            result = self.results.get(key)
            if result:
                lines += [f"<b>{title}</b>  ·  {result[1]}", escape(result[2])]
            else:
                lines += [f"<b>{title}</b>  ·  ключи заданы", "Проверка ещё не запускалась."]
            keyboard.append([button("Проверить " + title, f"check.{key}.{self.session}")])
        lines += [
            "",
            "<i>Только чтение. Время проверок указано по часам ПК.</i>",
            "Изменить ключи можно через Keys.cmd на ПК.",
        ]
        keyboard.append([button("‹ Главная", "menu", "primary")])
        return card(lines, keyboard)

    def game(self, route):
        lines = ["📱 <b>Дурак Онлайн</b>  ·  VSPhone", ""]
        keyboard = []
        if not self.configured.get("vs"):
            lines.append("Сначала подключите VSPhone на ПК через Connect.cmd.")
        else:
            action = f"check.game.{self.session}"
            if route == action:
                last = self.results.get("game")
                if last and time.monotonic() - last < 5:
                    lines.append("Подождите 5 секунд между проверками.")
                else:
                    result = self.check("game")
                    self.results["game"] = time.monotonic()
                    lines += [escape(result), "", f"<i>Проверено в {time.strftime('%H:%M:%S')} по часам ПК</i>"]
            else:
                lines.append("В профиле видны кредиты и монеты. За столом бот покажет карты, козырь и варианты хода.")
            lines += ["", "Проверяется один кадр. При смене хода обновите данные."]
            keyboard.append([button("Прочитать экран", action, "primary")])
        keyboard.append([button("‹ Главная", "menu"), button("Подключения", "services")])
        return card(lines, keyboard)

    def render(self, route):
        if route == "game" or route == f"check.game.{self.session}":
            return self.game(route)
        if route == "services" or route.startswith("check."):
            return self.connections(route)
        s = self.store.snapshot()
        cfg, stats = s["settings"], s["stats"]
        if route == "orders":
            route = "orders.active.0" if stats["pending"] else "orders.all.0"
        if route.startswith("orders."):
            return orders(s, route)
        running = bool(cfg["running"])
        if route == "lots":
            active = [lot for lot in s["lots"] if lot["enabled"]]
            lines = [
                "🏷 <b>Лоты</b>  ·  Симуляция",
                "",
                f"Цена за 1 млн  <b>{money(cfg['rate'])}</b>",
                f"Комиссия  {cfg['fee']}%",
                "",
            ]
            if active:
                table = [
                    f"{number(lot['amount']):>10} кр.  {money(lot['price']):>10}" for lot in active
                ]
                lines += ["<pre>" + "\n".join(table) + "</pre>"]
            else:
                lines.append("Все лоты отключены.")
            lines += ["", "<i>Изменить цены и номиналы можно в панели на ПК.</i>"]
            return card(lines, [footer(route)])
        if route == "players":
            lines = ["🃏 <b>Игроки</b>  ·  Симуляция"]
            for d in s["devices"]:
                delta = number(d["delta"])
                if d["delta"] > 0:
                    delta = "+" + delta
                lines += [
                    "",
                    f"<b>{escape(d['name'])}</b>  ·  "
                    + ("включён" if d["enabled"] else "отключён"),
                    f"Баланс  <b>{number(d['balance'])} кр.</b>",
                    f"Побед {d['wins']} из {d['games']}  ·  {delta} кр.",
                ]
            lines += [
                "",
                "<i>Это тестовые игроки. Для проверки арендованных телефонов откройте «Подключения».</i>",
            ]
            return card(lines, [[button("🔌 Подключения", "services")], footer(route)])
        if route == "control":
            lines = [
                "⚙️ <b>Управление</b>  ·  Симуляция",
                "",
                "🟢 Работает" if running else "⏸ Пауза",
                f"Ставка  {number(cfg['stake'])} кр.",
                f"Резерв  {number(cfg['reserve'])} кр.",
                f"Лимит за шаг  {number(cfg['limit'])} кр.",
                "",
                "<i>Кнопки меняют только симуляцию. На паузе партии и выдачи остановлены.</i>",
            ]
            keyboard = [[self.running(running, route)]]
            for key, name in (("farming", "автофарм"), ("delivery", "автовыдачу")):
                on = bool(cfg[key])
                keyboard.append(
                    [
                        button(
                            ("Выключить " if on else "Включить ") + name,
                            self.action(key, not on, route),
                        )
                    ]
                )
            keyboard.append(footer(route))
            return card(lines, keyboard)
        if route == "help":
            return card(
                [
                    "♣️ <b>Как пользоваться Трефой</b>",
                    "",
                    "Запусти Connect.cmd на ПК и оставь окно открытым.",
                    "Нажми «Обновить», чтобы увидеть свежие цифры.",
                    "Если кнопки устарели, отправь /menu.",
                    "",
                    "<b>Симуляция</b>  ·  Создай тестовый заказ в панели на ПК и следи за ним в «Заказах».",
                    "<b>/game</b>  ·  Проверь баланс или разбери текущую раздачу на VSPhone.",
                    "<b>Подключения</b>  ·  Проверь VSPhone и FunPay без аренды и изменения продаж.",
                    "",
                    "Ключи вводятся только на ПК через Keys.cmd.",
                ],
                [[button("‹ Главная", "menu", "primary")]],
            )
        balance = sum(d["balance"] for d in s["devices"])
        needs_review = sum(o["status"] == "review" for o in s["orders"])
        lines = [
            "♣️ <b>Трефа</b>  ·  Симуляция",
            "🟢 Работает" if running else "⏸ Пауза",
            "",
            f"<b>{number(balance)} кр.</b>  ·  общий баланс",
            f"Выдано  {number(stats['sent'])} кр.",
            f"Выручка  {money(stats['revenue'])}",
            "",
            f"В работе <b>{stats['pending']}</b>   ·   Завершено <b>{stats['closed']}</b>",
        ]
        if needs_review:
            lines.append(f"⚠️ Нужна сверка на ПК  ·  {needs_review}")
        lines += [
            "",
            "Автофарм "
            + ("вкл." if cfg["farming"] else "выкл.")
            + "   ·   Выдача "
            + ("вкл." if cfg["delivery"] else "выкл."),
            f"<i>Обновлено в {time.strftime('%H:%M:%S')} на ПК</i>",
        ]
        return card(
            lines,
            [
                [self.running(running, "menu")],
                [button(f"🧾 Заказы · {stats['pending']}", "orders"), button("🏷 Лоты", "lots")],
                [button("🃏 Игроки", "players"), button("⚙️ Управление", "control")],
                [button("📱 Стол и баланс · VSPhone", "game")],
                [button("🔌 Подключения", "services"), button("↻ Обновить", "menu", "primary")],
            ],
        )
