"""Manual, single-device controls for the local Trefa dashboard."""

import base64
import re
import secrets
import struct
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, HTTPSConnection, RemoteDisconnected
from urllib.parse import urlsplit

import game_view

OPERATIONS = frozenset(
    {
        "getLongGenerateUrl",
        "listInstalledApp",
        "getListInstalledApp",
        "startApp",
        "stopApp",
        "simulateTouch",
        "inputText",
        "padTaskDetail",
    }
)
MOSCOW = timezone(timedelta(hours=3))
MAX_FRAME = 8 * 1024 * 1024
MIN_CAPTURE_INTERVAL = 0.6
KEYS = {"back": 4, "home": 3, "recent": 187}
TASKS = {
    "-1": "Ошибка выполнения",
    "-2": "Выполнено частично",
    "-3": "Команда отменена",
    "-4": "Время выполнения истекло",
    "1": "В очереди",
    "2": "Выполняется",
    "3": "Выполнено",
}


class PhoneError(Exception):
    """Safe message for the local dashboard."""


class InvalidPreview(PhoneError):
    """The preview endpoint returned a payload that is not a usable image."""


class UnsupportedScreen(PhoneError):
    """Local recognition cannot use this screen orientation or shape."""


REFERENCE = (1080, 2220)


class Portrait:
    """Map one native screenshot to the recognition grid and gestures back."""

    def __init__(self, width, height):
        if width < 360 or not 1.7 <= height / width <= 2.45:
            raise UnsupportedScreen(f"Неподдерживаемый экран {width} × {height}.")
        self.size = width, height
        self.bands = [(0, REFERENCE[1], 0, height)]

    def adapt(self, image):
        if image.size != self.size:
            raise Temporary("Размер кадра изменился. Обновите экран.")
        w, h = self.size
        rw, rh = REFERENCE
        resampling = game_view.Image.Resampling
        if abs(h * rw / w - rh) > 15:
            # Some game layouts keep header and footer sizes proportional
            # to width. Change only the gap between the last row of settings
            # and the bottom controls, and only on a verified menu.
            top, bottom = 1100, 1500
            y1, y2 = round(top * w / rw), h - round((rh - bottom) * w / rw)
            bands = [(0, top, 0, y1), (top, bottom, y1, y2), (bottom, rh, y2, h)]
            probe = game_view.Image.new("RGB", (216, 444))
            for start, end, lower, upper in bands:
                probe.paste(image.resize((216, (end - start) // 5), resampling.BOX,
                                         box=(0, lower, w, upper)), (0, start // 5))
            phase = game_view._phase(probe)
            if phase in ("profile", "setup"):
                result = game_view.Image.new("RGB", REFERENCE)
                for start, end, lower, upper in bands:
                    result.paste(image.resize((rw, end - start), resampling.BILINEAR,
                                              box=(0, lower, w, upper)), (0, start))
                if phase == "profile" and not game_view.profile_values(result):
                    # The same landmarks also match a vertically stretched
                    # header. Keep the whole-frame transform only when both
                    # counters agree with that geometry on this very frame.
                    linear = image.resize(REFERENCE, resampling.BILINEAR)
                    if (game_view._phase(linear.resize((216, 444), resampling.BOX)) == "profile"
                            and game_view.profile_values(linear)):
                        self.bands = [(0, rh, 0, h)]
                        return linear
                self.bands = bands
                return result
        return image.resize(REFERENCE, resampling.BILINEAR)

    def native(self, x, y):
        w, h = self.size
        if type(x) is not int or type(y) is not int or not (0 <= x < REFERENCE[0] and 0 <= y < REFERENCE[1]):
            raise PhoneError("Касание за пределами кадра.")
        for start, end, lower, upper in self.bands:
            if start <= y < end:
                return (
                    min(w - 1, round(x * w / REFERENCE[0])),
                    min(h - 1, lower + round((y - start) * (upper - lower) / (end - start))),
                )
        raise PhoneError("Касание за пределами кадра.")


def local_frame(image, width, height):
    layout = None
    if (width, height) == REFERENCE:
        pixels, game = game_view.decode(image)
    else:
        layout = Portrait(width, height)
        pixels, game = game_view.decode(image, adapt=layout.adapt)
    if pixels is None:
        raise Temporary("Не удалось прочитать кадр.")
    return pixels, game, layout


class Temporary(PhoneError):
    """A read can be retried on the same device."""


class BeforeDispatch(Temporary):
    """The controller did not reach the action handler."""


class TransportError(Exception):
    """A network failure from the injected VSPhone request function."""


def expiry(row):
    # Different OpenAPI responses use epoch seconds, milliseconds or a date string.
    for field in ("signExpirationTimeTamp", "signExpirationTimeStamp", "signExpirationTime"):
        raw = str(row.get(field) or "").strip()
        if not raw:
            continue
        try:
            if re.fullmatch(r"[0-9]{10}(?:[0-9]{3})?", raw):
                dt = datetime.fromtimestamp(int(raw) / (1000 if len(raw) == 13 else 1), MOSCOW)
            else:
                if not re.fullmatch(
                    r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?", raw
                ):
                    continue
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))  # noqa: FURB162 - Python 3.10
                if dt.tzinfo is None:
                    return dt.strftime("%Y-%m-%d %H:%M:%S") + " (время VSPhone)"
                dt = dt.astimezone(MOSCOW)
            return dt.strftime("%d.%m.%Y %H:%M:%S МСК")
        except (ValueError, OverflowError, OSError):
            continue
    return "—"


def image_info(data):
    if not data:
        raise Temporary("Получен пустой кадр.")
    kind = None
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR" and len(data) >= 24:
        width, height = struct.unpack_from(">II", data, 16)
        kind = "png"
    elif data.startswith(b"\xff\xd8"):
        offset = 2
        while offset + 9 <= len(data) and data[offset] == 255:
            marker = data[offset + 1]
            if marker == 255:
                offset += 1
                continue
            length = int.from_bytes(data[offset + 2 : offset + 4], "big")
            if length < 2 or offset + 2 + length > len(data):
                break
            if marker in (192, 193, 194) and length >= 7:
                height, width = struct.unpack_from(">HH", data, offset + 5)
                kind = "jpeg"
                break
            offset += 2 + length
        if not kind:
            if not data.endswith(b"\xff\xd9"):
                raise Temporary("Получен неполный JPEG.")
            raise InvalidPreview("Не удалось прочитать размер кадра.")
    else:
        raise InvalidPreview("VSPhone не прислал изображение экрана.")
    if not (1 <= width <= 8192 and 1 <= height <= 8192 and width * height <= 18_000_000):
        raise PhoneError("Неожиданный размер кадра.")
    return kind, width, height


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise PhoneError("Сервер экрана перенаправил запрос. Повторите получение кадра.")


def wait_for_frame(started):
    """Space request starts, counting time already spent receiving the last frame."""
    delay = started + MIN_CAPTURE_INTERVAL + 0.04 - time.monotonic()
    if delay > 0:
        time.sleep(delay)


class PreviewChannel:
    """One HTTPS connection per serialized controller. Never cache pixels or commands."""

    def __init__(self):
        self.conn = None
        self.route = None
        self.last = 0
        self.started = -10

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        self.route = None

    def get(self, parsed, headers):
        host = parsed.hostname
        proxy = urllib.request.getproxies().get("https")
        route = (host, None, None)
        if proxy and not urllib.request.proxy_bypass(host):
            via = urlsplit(proxy)
            if via.scheme != "http" or via.username is not None or not via.hostname:
                # Delegate uncommon proxy configurations to the standard opener.
                self.close()
                return None
            route = (host, via.hostname, via.port or 80)
        if self.route != route or time.monotonic() - self.last > 12:
            self.close()
        path = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
        for attempt in range(2):
            reused = self.conn is not None
            if not reused:
                self.conn = HTTPSConnection(route[1] or host, route[2] or 443, timeout=6)
                if route[1]:
                    self.conn.set_tunnel(host, 443)
                self.route = route
            self.started = time.monotonic()
            try:
                self.conn.request("GET", path, headers=headers)
                with self.conn.getresponse() as response:
                    if 300 <= response.status < 400:
                        raise PhoneError("Сервер экрана перенаправил запрос.")
                    if response.status != 200:
                        raise Temporary("Кадр временно недоступен.")
                    expected = response.length
                    data = response.read(MAX_FRAME + 1)
                    if len(data) > MAX_FRAME:
                        raise PhoneError("Слишком большой кадр.")
                    if expected is not None and len(data) != expected:
                        raise Temporary("Получен неполный кадр.")
                    if response.will_close:
                        self.close()
                    self.last = time.monotonic()
                    return data
            except (RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                self.close()
                if not reused or attempt:
                    raise
                # The peer may have expired an idle socket. Only retry a preview GET.
                wait_for_frame(self.started)
            except (HTTPException, OSError, ValueError, PhoneError):
                self.close()
                raise


def download(url, *, channel=None):
    # Do not forward API headers, a signed preview URL or upstream exceptions to the browser.
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        if (
            parsed.scheme != "https"
            or parsed.username is not None
            or parsed.port not in (443, None)
            or not re.fullmatch(r"(?:[a-z0-9-]+\.)*(?:armcloud\.net|vsphone\.com)", host)
        ):
            raise PhoneError("Неизвестный адрес сервера экрана VSPhone.")
        req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
        data = channel.get(parsed, req.headers) if channel is not None else None
        if data is None:
            with urllib.request.build_opener(NoRedirect).open(req, timeout=6) as response:
                data = response.read(MAX_FRAME + 1)
    except (OSError, HTTPException):
        raise Temporary("Кадр временно недоступен.") from None
    except (ValueError, TypeError):
        raise PhoneError("Кадр недоступен. Обновите экран.") from None
    if len(data) > MAX_FRAME:
        raise PhoneError("Слишком большой кадр.")
    return data


def touch(action, p, width, height):
    if action in KEYS:
        return [
            {
                "actionType": n,
                "touchType": "keystroke",
                "keyCode": KEYS[action],
                "x": 0,
                "y": 0,
                "nextPositionWaitTime": 60 if n == 0 else 0,
            }
            for n in (0, 1)
        ]
    if action not in ("tap", "swipe"):
        raise PhoneError("Неизвестное действие.")

    def number(field, maximum):
        value = p.get(field)
        if type(value) is not int or not 0 <= value < maximum:
            raise PhoneError("Касание за пределами кадра.")
        return value

    x, y = number("x", width), number("y", height)
    start = {"actionType": 0, "x": x, "y": y, "nextPositionWaitTime": 60, "touchType": "gesture"}
    positions = [start]
    if action == "swipe":
        end_x, end_y = number("endX", width), number("endY", height)
        start.update(nextPositionWaitTime=24)
        for i in range(1, 11):
            positions.append(
                {
                    "actionType": 2,
                    "x": round(x + (end_x - x) * i / 10),
                    "y": round(y + (end_y - y) * i / 10),
                    "nextPositionWaitTime": 24,
                }
            )
        x, y = end_x, end_y
    positions.append({"actionType": 1, "x": x, "y": y})
    if action == "swipe":
        # This is a continuous touch drag. A gestureSwipe with XY moves was
        # acknowledged by VSPhone but did not move the page on the device.
        for event in positions:
            event.update(touchType="gesture", pressure=0.5, size=0.5)
    return positions


def one(data, code):
    if not isinstance(data, list) or len(data) != 1 or data[0].get("padCode") != code:
        raise PhoneError("Не удалось подтвердить выбранный телефон.")
    return data[0]


class Controller:
    """Never use a pad code, screenshot URL or upstream task ID supplied by the browser."""

    def __init__(self, request, project):
        self.request = request
        self.project = project
        self.lock = threading.Lock()
        self.devices = {}
        self.preview = PreviewChannel()
        self.last_action = -10

    def inventory(self):
        data = self.request("userPadList")
        if isinstance(data, dict):
            data = data["list"]
        rows = self.project(data)
        previous = {s["code"]: (ref, s) for ref, s in self.devices.items()}
        devices = {}
        for raw, public in zip(data, rows):
            code = raw["padCode"]
            if not isinstance(code, str) or not re.fullmatch(r"[A-Za-z0-9_-]{5,100}", code):
                raise PhoneError("Некорректный код устройства.")
            ref, s = previous.get(code, (secrets.token_urlsafe(16), {"code": code}))
            s["ready"] = public["status"] == "100"
            s["seen"] = time.monotonic()
            if not s["ready"]:
                s.pop("frame", None)
                s.pop("preview", None)
            devices[ref] = s
            public["ref"] = ref
        self.devices = devices
        return rows

    def frame(self, s, *, local=False):
        now = time.monotonic()
        if now - s.get("last_capture", -10) < MIN_CAPTURE_INTERVAL:
            raise Temporary("Подождите секунду и обновите экран.")
        s["last_capture"] = now
        s.pop("frame", None)
        code = s["code"]
        if s.get("preview_until", 0) <= time.time() or not s.get("preview"):
            rows = self.request(
                "getLongGenerateUrl",
                {"padCodes": [code], "format": "jpg", "quality": 80},
            )
            if not rows or (isinstance(rows, list) and len(rows) == 1 and not isinstance(rows[0], dict)):
                raise Temporary("VSPhone не вернул данные кадра.")
            result = one(rows, code)
            if not result.get("url") or result.get("success") is not True:
                raise Temporary("Экран пока недоступен. Повторите запрос позже.")
            try:
                until = int(result.get("expireAt") or 0)
            except (TypeError, ValueError, OverflowError):
                raise Temporary("Не прочитан срок действия кадра.") from None
            s["preview"] = result["url"]
            s["preview_until"] = min(
                time.time() + 180, (until / 1000 if until > 10**11 else until) - 10
            )
        # URL refreshes and a reconnect can push the actual GET past the
        # start of frame(). Pace subsequent captures from the latest request.
        s["last_capture"] = time.monotonic()
        try:
            image = download(s["preview"], channel=self.preview)
            kind, width, height = image_info(image)
        except PhoneError:
            s.pop("preview", None)
            raise
        finally:
            s["last_capture"] = max(s["last_capture"], self.preview.started)
        layout = None
        if local:
            pixels, game, layout = local_frame(image, width, height)
            # Keep original bytes local to the farm observer. Never expose them in a receipt.
            observer = getattr(self, "local_observer", None)
            if observer is not None:
                observer(image, game)
        else:
            pixels = f"data:image/{kind};base64," + base64.b64encode(image).decode("ascii")
            game = game_view.analyze(image)
        receipt = secrets.token_urlsafe(18)
        s["frame"] = (receipt, width, height, time.monotonic())
        if layout is not None:
            # The mapping belongs to this receipt, never to the device or
            # caller. Raw browser previews always use native coordinates.
            s["frame"] += (layout,)
            width, height = REFERENCE
        return {
            "frame": receipt,
            "width": width,
            "height": height,
            "image": pixels,
            "game": game,
        }

    def apps(self, s):
        code = s["code"]
        s["packages"] = set()
        s["installing"] = set()
        data = one(self.request("listInstalledApp", {"padCodes": [code]}), code)
        items = data.get("apps") or []
        if not items:
            items = self.request("getListInstalledApp", {"padCodeList": [code]}) or []
        apps = []
        for row in items:
            pkg = row.get("packageName")
            if isinstance(pkg, str) and str(row.get("appState")) in ("1", "2"):
                s["installing"].add(pkg)
            if (
                not isinstance(pkg, str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+", pkg)
                or str(row.get("appState", 0)) != "0"
                or pkg in s["packages"]
            ):
                continue
            s["packages"].add(pkg)
            apps.append({"name": str(row.get("appName") or pkg)[:90], "package": pkg})
        return sorted(apps, key=lambda a: a["name"].casefold())

    def action(self, s, p):
        if p.get("confirm") is not True:
            raise PhoneError("Сначала включите управление телефоном.")
        if "task" in s:
            raise PhoneError("Проверьте результат предыдущей команды.")
        frame = s.get("frame")
        if not frame or frame[0] != p.get("frame") or time.monotonic() - frame[3] > 45:
            raise PhoneError("Обновите экран перед командой.")
        if time.monotonic() - self.last_action < 2.1:
            raise PhoneError("VSPhone принимает касания с интервалом чуть больше 2 секунд.")
        code, action = s["code"], p["action"]
        params = {"padCodes": [code]}
        if action in ("start", "stop"):
            package = p.get("package")
            if package not in s.get("packages", set()):
                raise PhoneError("Выберите установленное приложение из списка.")
            if action == "stop" and p.get("confirmStop") is not True:
                raise PhoneError("Подтвердите остановку приложения.")
            method = action + "App"
            params["pkgName"] = package
        else:
            method = "simulateTouch"
            layout = frame[4] if len(frame) == 5 else None
            positions = touch(action, p, *(REFERENCE if layout else frame[1:3]))
            if layout and action not in KEYS:
                for event in positions:
                    event["x"], event["y"] = layout.native(event["x"], event["y"])
            params.update(
                width=frame[1],
                height=frame[2],
                pointCount=1,
                positions=positions,
            )
        s.pop("frame")
        return self._dispatch(s, method, params)

    def open_play_page(self, s):
        """Only for the internal onboarding worker, never a browser action."""
        if "task" in s or time.monotonic() - self.last_action < 2.1:
            raise BeforeDispatch("Дождитесь предыдущей команды.")
        s.pop("frame", None)
        return self._dispatch(s, "durakPlayPage", {"padCodes": [s["code"]]})

    def _dispatch(self, s, method, params):
        code = s["code"]
        self.last_action = time.monotonic()
        result = self.request(method, params)
        if result is None or result == [] or result == {}:
            raise Temporary("Нет подтверждения от VSPhone. Сверьте экран.")
        if isinstance(result, dict):
            result = [result]
        if not isinstance(result, list) or not result or any(not isinstance(item, dict) for item in result):
            raise Temporary("Нет подтверждения от VSPhone. Обновите экран.")
        # Never treat a different device as a dropped receipt.
        if any(item.get("padCode") != code for item in result):
            raise PhoneError("Не удалось подтвердить выбранный телефон.")
        tasks = set()
        for item in result:
            task = str(item.get("taskId") or "")
            if not task and str(item.get("taskStatus")) != "-1" and method == "simulateTouch":
                raise Temporary("Нет номера команды. Сверьте экран.")
            if (
                (method == "durakPlayPage" and str(item.get("vmStatus", 1)) == "0")
                or not task.isdecimal()
                or int(task) <= 0
                or str(item.get("taskStatus")) == "-1"
            ):
                raise PhoneError("Выполнение не подтверждено. Проверьте экран перед повтором.")
            tasks.add(int(task))
        s["task"] = (tasks, time.monotonic())
        return {"pending": True, "message": "VSPhone принял команду"}

    def task(self, s):
        if "task" not in s:
            raise PhoneError("Нет ожидающих команд.")
        tasks, start = s["task"]
        if time.monotonic() - start > 45:
            del s["task"]
            return {"pending": False, "done": False, "uncertain": True, "message": "Нет подтверждения. Сверьте экран."}
        rows = self.request("padTaskDetail", {"taskIds": sorted(tasks)})
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise Temporary("Нет ответа о состоянии команды.")
        if any(row.get("padCode") != s["code"] for row in rows):
            raise PhoneError("Не удалось подтвердить выбранный телефон.")
        statuses = {str(r.get("taskId")): str(r.get("taskStatus")) for r in rows}
        expected = set(map(str, tasks))
        if not statuses.keys() <= expected or any(n not in TASKS for n in statuses.values()):
            raise PhoneError("Неизвестный номер или статус команды.")
        if statuses.keys() != expected or any(n in ("1", "2") for n in statuses.values()):
            stage = "missing" if not statuses else "partial"
            if "1" in statuses.values():
                stage = "queued"
            elif statuses.keys() == expected and set(statuses.values()) == {"2"}:
                stage = "running"
            return {"pending": True, "done": False, "stage": stage, "message": "Ожидаем завершения"}
        status = next((v for v in statuses.values() if v != "3"), "3")
        del s["task"]
        if statuses and set(statuses.values()) <= {"-1", "-3"}:
            return {"pending": False, "done": False, "rejected": True, "message": TASKS[status]}
        if set(statuses.values()) == {"-4"}:
            return {"pending": False, "done": False, "expired": True, "message": TASKS[status]}
        return {"pending": False, "done": status == "3", "message": TASKS[status]}

    def handle(self, operation, p):
        if not self.lock.acquire(blocking=False):
            raise BeforeDispatch("Телефон занят. Дождитесь ответа VSPhone.")
        try:
            if operation == "phones":
                return self.inventory()
            ref = p.get("ref")
            s = self.devices.get(ref)
            if s and operation != "task" and time.monotonic() - s["seen"] > (60 if s["ready"] else 2):
                try:
                    self.inventory()
                except TransportError:
                    raise BeforeDispatch("Не удалось обновить список устройств.") from None
                s = self.devices.get(ref)
            if not s:
                raise PhoneError("Обновите список устройств.")
            if operation == "task":
                # The last status response can be lost after the server consumed it.
                if "task" not in s and p.get("reconcile") is True:
                    return {"pending": False, "done": False, "uncertain": True}
                return self.task(s)
            if not s["ready"]:
                raise BeforeDispatch("Телефон не готов. Проверьте его статус.")
            if operation == "frame":
                return dict(self.frame(s), pending="task" in s)
            if operation == "apps":
                return self.apps(s)
            if operation == "action":
                return self.action(s, p)
            raise PhoneError("Действие недоступно.")
        finally:
            self.lock.release()
