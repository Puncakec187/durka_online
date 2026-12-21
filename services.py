"""Optional connectors. No purchase methods. Real sales never enter the demo."""

import hashlib
import json
import re
import socket
import sqlite3
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from http.client import HTTPException, IncompleteRead

import tg_panel
import vsphone

KEYS = {}
DURAK_PACKAGE = "com.rstgames.durak"


class ExternalError(Exception):
    pass


class TemporaryError(ExternalError, vsphone.TransportError):
    """Transient upstream failure. Never retry a write on this signal."""


class ConnectionNotMade(TemporaryError):
    """DNS lookup or connection establishment failed before the request."""


class RateLimited(TemporaryError):
    """Explicit rate rejection with no task receipt."""


class UnchangedMessage(ExternalError):
    pass


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ExternalError("Сервис перенаправил запрос. Проверьте авторизацию.")


def fetch(url, headers, body=None, timeout=15):
    opener = urllib.request.build_opener(NoRedirect)
    request = urllib.request.Request(url, data=body, headers=headers)
    try:
        with opener.open(request, timeout=timeout) as response:
            payload = response.read(4_000_001)
            if len(payload) > 4_000_000:
                raise ExternalError("Слишком большой ответ сервиса")
            return payload.decode("utf-8")
    except (OSError, ValueError, HTTPException) as err:
        code = getattr(err, "code", None)
        if (
            isinstance(err, urllib.error.URLError)
            and code is None
            and isinstance(err.reason, (socket.gaierror, ConnectionRefusedError))
        ):
            raise ConnectionNotMade("Нет соединения с сервисом") from None
        if isinstance(err, urllib.error.HTTPError):
            with err:
                if code == 429:
                    try:
                        body = json.loads(err.read(4096) or b"{}")
                    except (ValueError, OSError, IncompleteRead):
                        body = None
                    if (
                        isinstance(body, dict)
                        and not body.get("data")
                        and not body.get("taskId")
                        and str(body.get("code", 429)) == "429"
                    ):
                        raise RateLimited("Слишком частые запросы · HTTP 429") from None
                if (
                    code == 400
                    and url.endswith("/editMessageText")
                    and b"message is not modified" in err.read(1024)
                ):
                    raise UnchangedMessage() from None
        transient = code in (408, 429, 500, 502, 503, 504) or (
            code is None and isinstance(err, (OSError, HTTPException, UnicodeDecodeError))
        )
        error = TemporaryError if transient else ExternalError
        failure = error(
            "Проверьте подключение и ключи." + (f" HTTP {code}" if code else "")
        )
        failure.status_code = code
        raise failure from None


def signed(secret, key, path, body, ts):
    data = (secret + str(ts) + path).encode() + (body or b"")
    return {
        "X-Access-Key": key,
        "X-Sign": hashlib.sha256(data).hexdigest(),
        "X-Timestamp": str(ts),
        "Content-Type": "application/json",
    }


def vs_request(path, params=None):
    if path == "durakPlayPage":
        # A single fixed Android intent, never a caller-provided command or URL.
        pads = params.get("padCodes") if isinstance(params, dict) else None
        if (
            not isinstance(pads, list) or len(pads) != 1
            or not isinstance(pads[0], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{5,100}", pads[0])
            or set(params) != {"padCodes"}
        ):
            raise ExternalError("Выберите один телефон VSPhone")
        path = "asyncCmd"
        params = {
            "padCodes": [pads[0]],
            "scriptContent": "am start -a android.intent.action.VIEW "
            f"-d market://details?id={DURAK_PACKAGE} -p com.android.vending",
        }
    elif path not in ("getCloudGoodList", "userPadList", *vsphone.OPERATIONS):
        raise ExternalError("Метод VSPhone недоступен")
    if path in vsphone.OPERATIONS and not isinstance(params, dict):
        raise ExternalError("Не заданы параметры устройства")
    key, secret = KEYS.get("VSPHONE_KEY"), KEYS.get("VSPHONE_SECRET")
    if not key or not secret:
        raise ExternalError("Сначала укажите ключи VSPhone и перезапустите панель")
    body = (
        None
        if path == "getCloudGoodList"
        else json.dumps(params or {}, separators=(",", ":"), ensure_ascii=False).encode()
    )
    uri = "/vsphone/api/padApi/" + path
    headers = signed(secret, key, uri, body, int(time.time()))
    try:
        response = json.loads(fetch("https://api.vsphone.com" + uri, headers, body, timeout=6))
    except json.JSONDecodeError:
        raise TemporaryError("Неполный ответ VSPhone") from None
    if not isinstance(response, dict) or (
        "data" not in response and str(response.get("code")) == "200"
    ):
        raise TemporaryError("Неполный ответ VSPhone")
    if str(response.get("code")) != "200":
        code = str(response.get("code"))
        if code == "429" and not response.get("data") and not response.get("taskId"):
            raise RateLimited("VSPhone отклонил запрос · 429")
        if code in ("None", "", "408", "429", "500", "502", "503", "504"):
            failure = TemporaryError("VSPhone временно недоступен")
        else:
            failure = ExternalError("VSPhone отклонил запрос" + (" · " + code if code.isdigit() else ""))
        failure.status_code = int(code) if code.isdecimal() and len(code) <= 8 else None
        raise failure
    return response["data"]


def catalog(data):
    out = []
    for group in data if isinstance(data, list) else [data]:
        for model in group["configs"]:
            regions = sorted(
                {
                    r["armCountryCode"]
                    for r in model.get("countryList", [])
                    if r.get("sellOutFlag") is False and r.get("armCountryCode")
                }
            )
            for g in model.get("goodTimes", []):
                if not str(g.get("goodPrice")).isdigit() or int(g["goodPrice"]) <= 0:
                    continue
                out.append(
                    {
                        "name": model["configName"],
                        "android": model.get("androidVersion", "—"),
                        "regions": regions,
                        "minutes": int(g["goodTime"]),
                        "price": int(g["goodPrice"]),
                        "units": int(g.get("equipmentNumber") or 1),
                        "sku": g["id"],
                    }
                )
    return sorted(out, key=lambda x: (x["minutes"], x["price"]))


def phones(data):
    if isinstance(data, dict):
        data = data["list"]
    return [
        {
            "name": r.get("padName") or r.get("configName", "Android"),
            "code": "…" + str(r["padCode"])[-4:],
            "status": str(r.get("cvmStatus", "—")),
            "expires": vsphone.expiry(r),
        }
        for r in data
    ]


class Sales(HTMLParser):
    """Minimal read-only first-page projection, ignore any non-sale markup."""

    void = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )

    def __init__(self):
        super().__init__()
        self.stack = []
        self.entries = []
        self.row = None
        self.title = ""
        self.table = False

    def handle_starttag(self, tag, attrs):
        if tag in self.void:
            return
        names = set((dict(attrs).get("class") or "").split())
        field = self.stack[-1][1] if self.stack else None
        if tag == "h1":
            field = "title"
        if "tc" in names or "tc-header" in names:
            self.table = True
        if tag == "a" and "tc-item" in names:
            self.row = {
                "id": "",
                "title": "",
                "price": "",
                "state": "возврат"
                if "warning" in names
                else "оплачен"
                if "info" in names
                else "прочее",
            }
            field = None
        if self.row:
            for name, key in [("tc-order", "id"), ("order-desc", "title"), ("tc-price", "price")]:
                if name in names:
                    field = key
        self.stack.append((tag, field))

    def handle_data(self, data):
        field = self.stack[-1][1] if self.stack else None
        if self.row and field:
            self.row[field] += data + " "
        elif field == "title":
            self.title += data

    def handle_endtag(self, tag):
        if tag == "a" and self.row:
            row = {k: " ".join(v.split())[:180] for k, v in self.row.items()}
            if re.fullmatch(r"#?[\w-]{3,48}", row["id"]) and row["title"]:
                self.entries.append(row)
            self.row = None
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                return

    def parse(self, text):
        self.feed(text)
        if not any(t in self.title.lower() for t in ("мои продажи", "my sales", "мої продажі")):
            raise ExternalError("Страница продаж не распознана. Проверьте сессию FunPay.")
        if not self.entries and not self.table:
            raise ExternalError("Таблица продаж не распознана")
        return self.entries


def sales():
    session = KEYS.get("FUNPAY_GOLDEN_KEY", "")
    if not re.fullmatch(r"[a-zA-Z0-9._~%=-]{10,512}", session):
        raise ExternalError("Проверьте локальную настройку FunPay")
    html = fetch(
        "https://funpay.com/orders/trade",
        {
            "Cookie": "golden_key=" + session,
            "Accept-Language": "ru",
            "User-Agent": "Trefa/0.2 (personal order viewer)",
        },
    )
    return Sales().parse(html)


def connected():
    return {
        "vs": bool(KEYS.get("VSPHONE_KEY") and KEYS.get("VSPHONE_SECRET")),
        "funpay": bool(KEYS.get("FUNPAY_GOLDEN_KEY")),
        "telegram": bool(KEYS.get("TELEGRAM_TOKEN") and KEYS.get("TELEGRAM_OWNER", "").isdigit()),
    }


def tg_call(method, params):
    token = KEYS["TELEGRAM_TOKEN"]
    if method not in (
        "getUpdates",
        "sendMessage",
        "sendRichMessage",
        "answerCallbackQuery",
        "editMessageText",
        "editMessageReplyMarkup",
        "setMyCommands",
    ) or not re.fullmatch(r"[0-9]+:[\w-]+", token):
        raise ExternalError("Проверьте токен Telegram")
    obj = json.loads(
        fetch(
            f"https://api.telegram.org/bot{token}/{method}",
            {"Content-Type": "application/json"},
            json.dumps(params).encode(),
            timeout=20,
        )
    )
    if not obj.get("ok"):
        raise ExternalError("Telegram отклонил запрос")
    return obj["result"]


def game_status():
    """Single read on demand. Don't replace the manual controls' frame receipt."""
    controller = vsphone.Controller(vs_request, phones)
    devices = controller.handle("phones", {})
    if not devices:
        return "В VSPhone нет доступных телефонов."
    if len(devices) != 1:
        return "Телефонов несколько. Выберите нужный в панели на ПК."
    if devices[0]["status"] != "100":
        return "Телефон пока не готов. Повторите проверку позже."
    try:
        status = controller.handle("frame", {"ref": devices[0]["ref"]})["game"]
    finally:
        controller.preview.close()
    if status["phase"] == "unavailable":
        return "Для чтения баланса на ПК нужна библиотека Pillow."
    if status["phase"] == "registration":
        return "Открыта регистрация. Завершите её на телефоне."
    if status["phase"] == "setup":
        return "Открыты настройки «Создать игру». Раздача ещё не началась."
    if status["phase"] == "table":
        return status["report"]
    if status["phase"] != "profile":
        return "Профиль и стол не распознаны. Дождитесь конца анимации и повторите проверку."
    if "credits" not in status or "coins" not in status:
        return "Профиль открыт, но цифры не удалось прочитать. Проверьте экран телефона."
    return (f"Кредиты   {tg_panel.number(status['credits'])}\n"
            f"Монеты    {tg_panel.number(status['coins'])}")


def check_service(key):
    """Keep account data, sales details and device identifiers out of chat."""
    try:
        if key == "game":
            return game_status()
        if key == "vs":
            devices = phones(vs_request("userPadList"))
            if not devices:
                return "Список получен. Телефонов нет."
            if len(devices) == 1:
                d = devices[0]
                status = {
                    "99": "загружается",
                    "100": "в норме",
                    "101": "снимок экрана",
                    "102": "перезагрузка",
                    "103": "сброс",
                    "104": "ошибка перезагрузки",
                    "105": "ошибка сброса",
                    "106": "обслуживание",
                    "119": "подготовка",
                }.get(d["status"], "уточните статус в кабинете")
                result = f"1 телефон · {status}."
                if d["expires"] != "—":
                    result += "\nАренда до " + d["expires"] + "."
                return result
            normal = sum(d["status"] == "100" for d in devices)
            dates = [
                f"{d['code']} · до {d['expires']}"
                for d in devices[:8]
                if d["expires"] != "—" and re.fullmatch(r"…[a-zA-Z0-9]{4}", d["code"])
            ]
            return "\n".join([f"Телефонов в норме — {normal} из {len(devices)}.", *dates])
        if key == "funpay":
            return f"Страница продаж доступна. Записей на первой странице — {len(sales())}."
    except vsphone.PhoneError:
        return "Экран телефона недоступен. Повторите проверку позже."
    except ExternalError:
        return "Нет подтверждения. Проверьте ключи и доступ к сервису в панели на ПК."
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return "Ответ не распознан. Проверьте подключение в панели на ПК."
    raise ValueError("Неизвестный сервис")


class TelegramBot:
    def __init__(self, store):
        self.store = store
        self.owner = KEYS["TELEGRAM_OWNER"]
        self.bot_id = KEYS["TELEGRAM_TOKEN"].split(":")[0]
        self.panel = tg_panel.Panel(store, connected(), check_service)
        self.started = int(time.time())
        self.menu_installed = False

    def send(self, content):
        tg_call("sendMessage", {"chat_id": self.owner, **content})

    def update(self, update):
        if "callback_query" in update:
            self.callback(update["callback_query"])
            return
        msg = update.get("message", {})
        if msg.get("date", 0) < self.started or time.time() - msg["date"] > 90:
            return
        route = tg_panel.command_route(self.store, msg, self.owner)
        if not route:
            return
        self.send(self.panel.render(route))
        if not self.menu_installed:
            try:
                tg_call(
                    "setMyCommands",
                    {
                        "scope": {"type": "chat", "chat_id": self.owner},
                        "commands": [
                            {"command": k, "description": v} for k, v in tg_panel.COMMANDS.items()
                        ],
                    },
                )
                self.menu_installed = True
            except ExternalError:
                pass  # The inline keyboard works independently of the slash-command menu.

    def callback(self, query):
        msg = query.get("message", {})
        data = query.get("data", "")
        if not (
            tg_panel.private_owner(query.get("from", {}), msg.get("chat", {}), self.owner)
            and str(msg.get("from", {}).get("id")) == self.bot_id
            and msg.get("message_id")
            and query.get("id")
            and isinstance(data, str)
            and data.startswith("tf:")
        ):
            return
        route, toast = self.panel.resolve(data[3:])
        ack = {"callback_query_id": query["id"]}
        if toast:
            ack["text"] = toast
        try:
            tg_call("answerCallbackQuery", ack)
        except ExternalError:
            pass  # An expired callback can still be followed by a fresh view.
        content = self.panel.render(route)
        try:
            tg_call(
                "editMessageText",
                {
                    "chat_id": self.owner,
                    "message_id": msg["message_id"],
                    **content,
                },
            )
        except UnchangedMessage:
            pass

    def completed(self, count):
        self.send(
            tg_panel.card(
                ["✅ <b>Трефа</b>  ·  Симуляция", f"Завершено новых заказов — {count}."],
                [
                    [
                        tg_panel.button("Все заказы", "orders.all.0"),
                        tg_panel.button("Главная", "menu", "primary"),
                    ]
                ],
            )
        )


def telegram(store, stop, health):
    bot = TelegramBot(store)
    offset = -1
    closed = store.snapshot()["stats"]["closed"]
    while not stop.is_set():
        try:
            updates = tg_call(
                "getUpdates",
                {"offset": offset, "timeout": 6, "allowed_updates": ["message", "callback_query"]},
            )
            health["tg"] = "На связи"
            for u in updates:
                offset = u["update_id"] + 1
                bot.update(u)
            count = store.snapshot()["stats"]["closed"]
            if count > closed:
                bot.completed(count - closed)
                closed = count
        except (
            ExternalError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            sqlite3.Error,
        ):
            health["tg"] = "Ошибка связи"
            stop.wait(15)
