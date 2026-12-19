"""Telegram dashboard text. Both formats use the same snapshot and row values."""

from html import escape


def amount(v):
    if v is None:
        return "—"
    if abs(v) >= 1000000:
        return f"{v / 1000000:.2f}".rstrip("0").rstrip(".").replace(".", ",") + " КК"
    if abs(v) >= 10000:
        return f"{v / 1000:.1f}".rstrip("0").rstrip(".").replace(".", ",") + " К"
    return f"{v:,}".replace(",", " ")


def rub(v):
    return (
        f"{v / 100:,.2f}".replace(",", " ").replace(".", ",").removesuffix(",00") + " ₽"
    )


def delta(n):
    return ("+" if n > 0 else "") + amount(n)


def _table(headers, rows):
    """Native striped table plus a compact monospace version for plain messages."""

    def row(values, tag):
        cells = []
        for i, value in enumerate(values):
            align = "right" if i else "left"
            cell = escape(value)
            if i and tag == "td":
                cell = f"<b>{cell}</b>"
            cells.append(f'<{tag} align="{align}">{cell}</{tag}>')
        return "<tr>" + "".join(cells) + "</tr>"

    rich = "<table striped compact>" + row(headers, "th")
    rich += "".join(row(values, "td") for values in rows) + "</table>"

    # Emoji in the first column occupy two display cells on mobile clients.
    def width(s):
        return len(s) + int(s.startswith(("🟢", "⚪")))

    columns = [max(map(width, col)) for col in zip(headers, *rows, strict=True)]
    lines = []
    for a, b, c in [headers, *rows]:
        lines.append(
            a + " " * (columns[0] - width(a)) + f" {b:>{columns[1]}} {c:>{columns[2]}}"
        )
    return "<pre>" + escape("\n".join(lines)) + "</pre>", rich


def _orders(n):
    if 11 <= n % 100 <= 14:
        return "заказов"
    if n % 10 == 1:
        return "заказ"
    return "заказа" if 2 <= n % 10 <= 4 else "заказов"


def _farm_stats(x):
    minutes = x["seconds"] // 60
    return [
        str(x["games"]),
        f"{round(100 * x['wins'] / x['games'])} %" if x["games"] else "—",
        delta(x["won"]),
        delta(x["lost"]),
        delta(x["total"]),
        f"{minutes // 60} ч {minutes % 60:02} мин",
    ]


def _sales(x):
    return [str(x["n"]), rub(x["money"]), amount(x["credits"])]


def dashboard(data, farm=False, *, notes=(), footer=""):
    """Build Telegram HTML and rich HTML without embedding or uploading media."""
    today, week = data["today"], data["week"]
    devices = data["phones"]
    sales_ok = data["sales"] and not data["fp_error"] and not data["partial"]
    online = sum(bool(p["online"]) for p in devices)
    network = f"В сети <b>{online} из {len(devices)}</b>"
    enabled = data["farm" if farm else "delivery"]
    if farm:
        title = "Фарм кредитов"
        headline = f"Сегодня <b>{delta(today['total'])} кр.</b>"
        status = "Фарм включён" if enabled else "Фарм на паузе"
        selected = sum(bool(p["enabled"]) for p in devices)
        busy = sum(
            bool(p["online"] and p["enabled"] and p["job"] == "farm" and not p["guard"])
            for p in devices
        )
        detail = (
            f"{network}   ·   Выбрано <b>{selected}</b>   ·   За столом <b>{busy}</b>"
        )
        names = ["Партии", "Победы", "Выиграно", "Проиграно", "Итог", "За столом"]
        stats = ("Статистика", "Сегодня", "7 дней")
        values = _farm_stats(today), _farm_stats(week)
    else:
        title = "Durak Credits"
        status = "Выдача включена" if enabled else "Выдача на паузе"
        farm_state = "включён" if data["farm"] else "на паузе"
        detail = (
            f"{network}   ·   Фарм {farm_state}\n"
            f"В работе <b>{data['pending']}</b>   ·   На сверке <b>{data['review']}</b>"
        )
        names = ["Заказы", "Выручка", "Кредиты"]
        stats = ("Продажи", "Сегодня", "7 дней")
        if sales_ok:
            values = _sales(today), _sales(week)
            n, revenue, credits = values[0]
            headline = (
                f"Закрыто сегодня   <b>{n} {_orders(today['n'])}</b>\n"
                f"Выручка <b>{revenue}</b>   ·   Кредиты <b>{credits}</b>"
            )
        else:
            headline = "Нет полной сводки продаж за сегодня."
            values = ["—"] * 3, ["—"] * 3

    title = "♣ Трефа / " + title
    status = ("🟢 " if enabled else "🟡 ") + status

    def paragraph(text):
        return "<p>" + text.replace("\n", "<br>") + "</p>"

    text = [f"<b>{title}</b>\n{headline}", f"<b>{status}</b>\n{detail}"]
    rich = [
        f"<h2>{title}</h2>",
        paragraph(headline),
        "<hr/>",
        f"<h3>{status}</h3>",
        paragraph(detail),
    ]

    def table(headers, rows):
        plain, formatted = _table(headers, rows)
        text.append(plain)
        rich.append(formatted)

    table(stats, list(zip(names, *values, strict=True)))
    if devices:
        rows = [
            (
                ("🟢 " if p["online"] else "⚪ ") + f"Телефон {p['display_number']}",
                delta(p["gain"]),
                amount(p["balance"]),
            )
            for p in devices[:12]
        ]
        table(("Телефоны", "Фарм за день", "Баланс"), rows)
        if len(devices) > len(rows):
            notes = [
                f"Остальные устройства ({len(devices) - len(rows)}) в /phones.",
                *notes,
            ]
    else:
        text.append("<b>Телефоны</b>\nНет данных VSPhone")
        rich.append("<h3>Телефоны</h3><p>Нет данных VSPhone</p>")
    if notes:
        note = escape("\n".join(notes))
        text.append(note)
        rich.append(paragraph(note))
    if footer:
        text.append("<i>" + escape(footer) + "</i>")
        rich.append("<footer>" + escape(footer).replace("\n", "<br>") + "</footer>")
    return "\n\n".join(text), "".join(rich)
