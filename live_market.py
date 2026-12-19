"""Read the seller's trade list, and only the buyer's messages for matched orders."""

import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from html.parser import HTMLParser
from typing import ClassVar
from urllib.parse import urlencode

import services

MSK = timezone(timedelta(hours=3))
MONTHS = [
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
]
LOTS = (10000, 25000, 50000, 100000, 200000, 250000, 500000, 1000000, 2000000, 5000000)
STAKES = (
    100,
    250,
    500,
    1000,
    2500,
    5000,
    10000,
    25000,
    50000,
    100000,
    250000,
    500000,
    1000000,
    2500000,
    5000000,
    10000000,
)
DEFAULT_TITLE = "Дурак Онлайн · {amount} кредитов · Приватный стол"
DEFAULT_DESC = (
    "{amount} кредитов. После оплаты создайте приватную игру на двоих, 36 карт, "
    "обычная скорость. Передайте ник и код комнаты в чате заказа. Не присылайте пароль аккаунта."
)
PAYMENT = "Спасибо за оплату! Бот запросит ник и баланс. Никаких паролей от аккаунта и кодов входа не нужно."
VIDEO_DESC = (
    "{amount} кредитов. Укажите игровой ник и текущий баланс после оплаты. "
    "Добавьте указанный аккаунт в друзья на согласованном сервере и примите приглашение за стол. "
    "Оставайтесь в игре до завершения заказа. Не присылайте пароль аккаунта."
)


def draft(amount, cfg):
    if amount not in LOTS:
        raise ValueError("Номинал")

    def fill(key):
        value = cfg[key]
        if (
            key == "description"
            and value == DEFAULT_DESC
            and cfg.get("mode") == "invite"
        ):
            value = VIDEO_DESC
        return value.replace("{amount}", f"{amount:,}".replace(",", " "))

    title = fill("title")
    if "{amount}" not in cfg["title"]:
        title = f"{amount} кредитов · {title}"
    return {
        "node_id": 1337,
        "fields[quantity]": f"{amount} кредитов"
        if amount <= 1000000
        else "Другое количество",
        "fields[summary][ru]": title,
        "fields[desc][ru]": fill("description"),
        "fields[payment_msg][ru]": PAYMENT,
        "price": f"{Decimal(cfg['rate']) * amount / 1000000:.2f}",
        "active": False,
    }


def page(path, cursor=None):
    if not re.fullmatch(
        r"orders/(?:trade|[A-Za-z0-9_-]{3,48}/)|lots/1337/trade|chat/\?node=\d{1,20}",
        path,
    ):
        raise ValueError("Недопустимый адрес FunPay")
    key = services.KEYS.get("FUNPAY_GOLDEN_KEY", "")
    if not re.fullmatch(r"[a-zA-Z0-9._~%=-]{10,512}", key):
        raise services.ExternalError("Недоступна сессия FunPay")
    body = None
    headers = {
        "Cookie": "golden_key=" + key,
        "Accept-Language": "ru",
        "User-Agent": "Trefa/0.4 (personal order viewer)",
    }
    if cursor:
        if path != "orders/trade" or len(cursor) > 256:
            raise ValueError("Некорректная страница")
        body = urlencode({"continue": cursor}).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    return services.fetch("https://funpay.com/" + path, headers, body)


def epoch(s, now):
    s = s.lower().replace("ё", "е").strip()
    match = re.fullmatch(
        r"(сегодня|вчера|(\d{1,2}) ([а-я]+)(?: (\d{4}))?),?\s+(\d{1,2}):(\d\d)", s
    )
    if not match:
        return None
    d = datetime.fromtimestamp(now, MSK)
    try:
        if match[2]:
            d = d.replace(
                year=int(match[4] or d.year),
                month=MONTHS.index(match[3]) + 1,
                day=int(match[2]),
            )
            if not match[4] and d.timestamp() > now + 86400:
                d = d.replace(year=d.year - 1)
        elif match[1] == "вчера":
            d -= timedelta(days=1)
        return int(
            d.replace(
                hour=int(match[5]), minute=int(match[6]), second=0, microsecond=0
            ).timestamp()
        )
    except ValueError:
        return None


def quantity(s):
    s = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d)", "", s.casefold().replace("к", "k"))
    result = set()
    for val, unit in re.findall(
        r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(kk|млн|k(?!редит)|тыс\.?|(?=kредит))", s
    ):
        v = Decimal(val.replace(",", "."))
        amount = v * (1000000 if unit in ("kk", "млн") else 1000 if unit else 1)
        if amount == int(amount) and amount > 0:
            result.add(int(amount))
    count = re.search(r"(\d+)\s*шт", s)
    if count and int(count[1]) != 1:
        return 0
    return next(iter(result)) if len(result) == 1 and next(iter(result)) in LOTS else 0


def money(s):
    m = re.fullmatch(
        r"(\d{1,10}(?:[.,]\d{1,2})?)(?:₽|руб\.?|RUB)",
        re.sub(r"\s", "", s),
        re.IGNORECASE,
    )
    return int(Decimal(m[1].replace(",", ".")) * 100) if m else None


class Trade(HTMLParser):
    fields: ClassVar = {
        "tc-order": "id",
        "tc-status": "state",
        "tc-date-time": "date",
        "tc-price": "price",
        "order-desc": "desc",
        "text-muted": "category",
        "media-user-name": "buyer",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.rows = []
        self.row = None
        self.title = ""
        self.table = False
        self.cursor = None
        self.partial = False
        self.offers = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "input" and a.get("name") == "continue":
            self.cursor = a.get("value")
        if tag in services.Sales.void:
            return
        names = set((a.get("class") or "").split())
        field = self.stack[-1][1] if self.stack else None
        if tag == "h1":
            field = "title"
        if names & {"tc", "tc-header"}:
            self.table = True
        if tag == "a" and "tc-item" in names:
            self.offers += 1
            self.row = dict.fromkeys(self.fields.values(), "")
            self.row["uid"] = ""
            field = None
        if self.row:
            for cls, key in self.fields.items():
                if cls in names and (key != "category" or field == "desc"):
                    field = key
            if field == "buyer":
                user = re.search(r"/users/(\d+)/", a.get("data-href", ""))
                if user:
                    self.row["uid"] = user[1]
        self.stack.append((tag, field))

    def handle_endtag(self, tag):
        if tag == "a" and self.row:
            self.rows.append({k: " ".join(v.split()) for k, v in self.row.items()})
            self.row = None
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        field = self.stack[-1][1] if self.stack else None
        if field == "title":
            self.title += data
        elif self.row and field in self.row:
            self.row[field] += data + " "

    def sales(self, now):
        if "мои продажи" not in self.title.lower() or not (self.table or self.rows):
            raise services.ExternalError("Сессия или разметка FunPay изменилась")
        for r in self.rows:
            cat = r["category"].casefold()
            if "дурак онлайн" not in cat or "кредит" not in cat:
                if not cat:
                    self.partial = True
                continue
            oid = r["id"].lstrip("#")
            if not re.fullmatch(r"[A-Za-z0-9_-]{3,48}", oid):
                self.partial = True
                continue
            status = {
                "оплачен": "paid",
                "закрыт": "closed",
                "возврат": "refund",
                "возвращен": "refund",
            }.get(r["state"].casefold(), "unknown")
            yield {
                "oid": oid,
                "buyer": r["buyer"][:64],
                "uid": r["uid"],
                "ts": epoch(r["date"], now),
                "amount": quantity(r["desc"]),
                "kopecks": money(r["price"]),
                "state": status,
            }


def poll(now):
    cursor = None
    rows = {}
    partial = False
    for _ in range(8):
        parser = Trade()
        parser.feed(page("orders/trade", cursor))
        for order in parser.sales(now):
            rows.setdefault(order["oid"], order)
        partial |= parser.partial
        cursor = parser.cursor
        if not cursor:
            break
        oldest = epoch(parser.rows[-1]["date"], now) if parser.rows else None
        if oldest and oldest < now - 8 * 86400:
            break
    else:
        partial = True
    return list(rows.values()), partial


def count_offers():
    p = Trade()
    p.feed(page("lots/1337/trade"))
    if "ваши предложения" not in p.title.lower():
        raise services.ExternalError("Предложения недоступны")
    return p.offers


def chat_for(order):
    """Match both participant IDs. Never choose a contact from display name alone."""
    import html
    import json
    from http.cookiejar import Cookie, CookieJar
    from urllib import request

    uid = order["uid"]
    oid = order["oid"]
    if not uid.isdecimal() or not re.fullmatch(r"[A-Za-z0-9_-]{3,48}", oid):
        raise ValueError("Нет идентификатора покупателя")
    jar = CookieJar()
    jar.set_cookie(
        Cookie(
            0,
            "golden_key",
            services.KEYS["FUNPAY_GOLDEN_KEY"],
            None,
            False,
            "funpay.com",
            False,
            False,
            "/",
            True,
            True,
            None,
            True,
            None,
            None,
            {},
            False,
        )
    )
    pool = request.build_opener(services.NoRedirect, request.HTTPCookieProcessor(jar))

    def call(path, payload=None):
        headers = {"Accept-Language": "ru", "User-Agent": "Trefa/0.4 (seller)"}
        if payload or path.startswith("chat/"):
            headers["X-Requested-With"] = "XMLHttpRequest"
        req = request.Request(
            "https://funpay.com/" + path, urllib_body(payload), headers
        )
        with pool.open(req, timeout=12) as res:
            return res.read(4000000).decode()

    def urllib_body(payload):
        return urlencode(payload).encode() if payload else None

    content = call("orders/" + oid + "/")
    match = re.search(r'data-app-data="([^"]+)"', content)
    app = json.loads(html.unescape(match[1])) if match else {}
    me = str(app.get("userId") or app.get("user_id") or "")
    token = app.get("csrf-token") or app.get("csrfToken")
    if not me.isdecimal() or me == uid or not token:
        raise ValueError("Нет данных сессии")
    targets = set()
    for tag in re.findall(r"<(?:div|a)\b[^>]{1,2500}>", content):
        attrs = dict(re.findall(r'([\w-]+)="([^"]*)"', tag))
        if (
            "chat" not in attrs.get("class", "").split()
            and "chat-float" not in attrs.get("class", "").split()
        ):
            continue
        node = attrs.get("data-id", "")
        if node.isdecimal():
            targets.add(node)
    if len(targets) != 1:
        raise ValueError("Чат заказа не найден")
    node = targets.pop()
    conversation = json.loads(
        call("chat/history?node=" + node + "&last_message=9999999999999999999")
    )["chat"]
    if conversation["node"]["name"] not in (f"users-{me}-{uid}", f"users-{uid}-{me}"):
        raise ValueError("Другой собеседник")
    msgs = []
    for msg in conversation.get("messages", []):
        text = re.search(
            r'<div\b[^>]*class="[^"]*chat-msg-text[^"]*"[^>]*>(.*?)</div>',
            msg.get("html", ""),
            re.DOTALL,
        )
        if text:
            body = html.unescape(re.sub(r"<[^>]*>", "", text[1])).strip()
            msgs.append((int(msg["id"]), str(msg.get("author")), body))

    def send(text):
        req = {
            "action": "chat_message",
            "data": {"node": int(node), "last_message": -1, "content": text},
        }
        result = json.loads(
            call(
                "runner/",
                {"objects": "[]", "request": json.dumps(req), "csrf_token": token},
            )
        )
        if not isinstance(result.get("response"), dict) or result["response"].get(
            "error"
        ):
            raise ValueError("Не подтверждена отправка")

    return sorted(msgs), send


def reply(order, body):
    """Only parse the answer appropriate for this exact step."""
    phase = order["stage"]
    body = body.strip()
    if (
        phase == "nick"
        and re.fullmatch(r"[\w .-]{2,28}", body)
        and not body.isdecimal()
    ):
        return {
            "nick": body,
            "stage": "nick_ok",
        }, f"Игровой ник «{body}». Отправьте + для подтверждения или − для исправления."
    if phase in ("nick_ok", "balance_ok") and body in ("-", "−"):
        if phase == "nick_ok":
            return {"nick": "", "stage": "nick"}, "Пришлите исправленный игровой ник."
        return {
            "wallet": None,
            "stage": "balance",
        }, "Пришлите исправленный баланс в кредитах."
    if phase == "nick_ok" and body == "+":
        return {
            "stage": "balance"
        }, "Сколько кредитов сейчас у вас в игре? Отправьте число без сокращений."
    if phase == "balance" and re.fullmatch(r"[0-9]{1,10}", body.replace(" ", "")):
        wallet = int(body.replace(" ", ""))
        return {
            "wallet": wallet,
            "stage": "balance_ok",
        }, f"Баланс {wallet} кредитов. Подтвердите знаком + или исправьте знаком −."
    if phase == "balance_ok" and body == "+":
        if order["mode"] == "private":
            return (
                {"stage": "room"},
                "Создайте приватный стол на двоих, 36 карт. Отправьте ставку и цифровой код комнаты через |. Не присылайте пароли от аккаунтов.",
            )
        return {
            "stage": "queue"
        }, "Данные приняты. Дождитесь сообщения о свободном телефоне."
    if phase == "room" and re.fullmatch(r"[0-9]{3,8}\s*\|\s*[0-9]{2,8}", body):
        stake, pin = map(str.strip, body.split("|"))
        if int(stake) in STAKES and int(stake) <= order["wallet"]:
            return {
                "stage": "queue",
                "stake": int(stake),
                "pin": pin,
            }, "Стол принят. Дождитесь сообщения о подключении."
    return None
