"""Owner-initiated Google Play setup on a single existing VSPhone device."""

import secrets
import time
from dataclasses import dataclass, field

import live_turns as vision
import play_screen
import services
import vsphone
from live import identifier, now

CHECK = "1/4 · Проверяю экран и установленные приложения."
STORE = "2/4 · Открываю «Дурак Онлайн» в Google Play."
DOWNLOAD = "2/4 · Жду установки игры из Google Play."
GAME = "3/4 · Запускаю игру и проверяю вход."
AUTH = "3/4 · Проверяю вход через Google Play."
PROFILE = "4/4 · Сверяю баланс в профиле на двух кадрах."
PROFILE_TIMEOUT = (
    "Профиль найден. Не удалось дважды прочитать одинаковый баланс кредитов и монет. "
    "Закройте всплывающие окна, оставьте вкладку «Профиль» открытой и нажмите «Продолжить»."
)
CANCELLED = "Настройка отменена. Телефон отключён."
STALE = "Настройка изменилась. Откройте карточку телефона заново."
MANUAL_STORE = (
    "Откройте VSPhone. Если Google запросил вход, завершите его на телефоне. "
    "Проверьте страницу «Дурак Онлайн» от Magic Board в Google Play. "
    "Если магазин не открылся, найдите игру по com.rstgames.durak. "
    "Затем нажмите «Продолжить»."
)
MANUAL_GAME = (
    "Завершите вход в игру на телефоне. Выберите свой аккаунт Google, "
    "если потребуется. Откройте вкладку «Профиль» и нажмите «Продолжить»."
)
STORE_TIMEOUT = (
    "Бот не смог подтвердить кнопку «Установить» на двух кадрах. "
    "Откройте карточку «Дурак Онлайн» от Magic Board и нажмите «Продолжить». "
    "Если это повторится, установите игру в Google Play вручную и нажмите «Продолжить»."
)
DOWNLOAD_TIMEOUT = (
    "VSPhone пока не подтвердил установку игры. Проверьте загрузку в Google Play. "
    "Когда появится «Играть» или «Открыть», нажмите «Продолжить»."
)
INTERRUPTED = (
    "Настройка приостановлена. Проверьте экран VSPhone и завершите ввод данных "
    "на телефоне перед продолжением."
)
UNSUPPORTED = (
    "Магазин или игра сообщает об ограничении устройства. "
    "Проверьте совместимость Android и доступность Google Play в VSPhone."
)


@dataclass
class Session:
    key: str
    resuming: bool = False
    token: str = field(default_factory=lambda: secrets.token_hex(6))
    stage: str = CHECK
    waiting: str = ""
    since: float = field(default_factory=time.monotonic)
    previous: tuple | None = None
    failures: int = 0


def _available(db, p):
    code = db.refs.get(p["id"])
    return (
        p["online"]
        and not db.info["vs_error"]
        and db.info["vs"]
        and 0 <= now() - db.info["vs"] < 90
        and code
        and identifier(code) == p["key"]
        and not (
            p["enabled"]
            or p["guard"]
            or p["stake"]
            or p["oid"]
            or p["started"] is not None
            or p["baseline"] is not None
        )
        and not db.one(
            "SELECT 1 FROM orders WHERE state='paid' AND phone=?", (p["id"],)
        )
    )


def _new(db, p):
    return (
        p
        and not p["job"]
        and p["balance"] is None
        and not p["nick"]
        and p["phase"] not in ("profile", "table")
        and _available(db, p)
        and not db.one("SELECT 1 FROM games WHERE phone=?", (p["id"],))
    )


def candidates(db):
    with db.lock:
        return [
            p
            for p in db.sql("SELECT * FROM numbered_phones ORDER BY id")
            if _new(db, p)
        ]


def start(db, pid, expected_key):
    with db.lock:
        p = db.phone(pid)
        if not _new(db, p) or p["key"] != expected_key:
            return "Телефон уже настроен, занят или недоступен. Обновите список."
        port = db.ports.get(pid)
        if port and not port.lock.acquire(blocking=False):
            return (
                "Телефон завершает проверку экрана. Повторите через несколько секунд."
            )
        try:
            if port and (
                port.code != db.refs.get(pid)
                or ("task" in port.s and p["status"] != CANCELLED)
            ):
                return "Дождитесь завершения предыдущей команды на телефоне."
            changed = db.db.execute(
                """UPDATE phones SET job='onboard',status=? WHERE id=? AND key=?
                AND job='' AND enabled=0 AND guard=0 AND online=1 AND balance IS NULL""",
                (CHECK, pid, expected_key),
            ).rowcount
            if not changed:
                return STALE
            db.setups[pid] = Session(expected_key, resuming=p["status"] == CANCELLED)
            db.views.pop(pid, None)
            return ""
        finally:
            if port:
                port.lock.release()


def view(db, pid):
    with db.lock:
        run = db.setups.get(pid)
        p = db.phone(pid)
        if not run or not p or p["job"] != "onboard" or p["key"] != run.key:
            return None
        text = run.waiting or p["status"]
        if not p["online"] or db.info["vs_error"]:
            text = "Нет связи с VSPhone. Жду подключения.\n" + text
        return run.token, text, bool(run.waiting)


def pause_all(db):
    with db.lock:
        for p in db.sql("SELECT id,key FROM phones WHERE job='onboard'"):
            db.setups[p["id"]] = Session(p["key"], waiting=INTERRUPTED)
        db.sql(
            "UPDATE phones SET enabled=0,status=? WHERE job='onboard'", (INTERRUPTED,)
        )


def resume(db, pid, token):
    with db.lock:
        current = view(db, pid)
        if not current or current[0] != token or not current[2]:
            return STALE
        p = db.phone(pid)
        if not _available(db, p):
            return "Дождитесь подключения телефона и обновите список."
        previous = db.setups[pid]
        # Check the package again. Never replay a tap from an old screen.
        db.setups[pid] = Session(previous.key, resuming=True)
        db.sql("UPDATE phones SET status=? WHERE id=?", (CHECK, pid))
        return ""


def cancel(db, pid, token):
    with db.lock:
        current = view(db, pid)
        if not current or current[0] != token:
            return STALE
        db.setups.pop(pid)
        db.sql(
            "UPDATE phones SET job='',status=?,enabled=0 WHERE id=? AND job='onboard'",
            (CANCELLED, pid),
        )
        return ""


def _owns(port, run):
    db, pid = port.db, port.pid
    with db.lock:
        p = db.phone(pid)
        return (
            db.setups.get(pid) is run
            and not run.waiting
            and not (port.stop and port.stop.is_set())
            and p
            and p["job"] == "onboard"
            and p["key"] == run.key
            and db.refs.get(pid) == port.code
            and _available(db, p)
        )


def _status(port, run, text, *, wait=False):
    db, pid = port.db, port.pid
    with db.lock:
        if db.setups.get(pid) is not run:
            return
        if wait:
            run.waiting = text
            run.token = secrets.token_hex(6)
        elif run.stage != text:
            run.stage = text
            run.since = time.monotonic()
        run.previous = None
        db.sql("UPDATE phones SET status=? WHERE id=? AND job='onboard'", (text, pid))


def _finish(port, run, counters):
    db, pid = port.db, port.pid
    with db.lock:
        if not _owns(port, run):
            return
        text = "✅ Профиль открыт, баланс подтверждён. Проверьте аккаунт и нажмите «Использовать»."
        db.sql(
            """UPDATE phones SET job='',enabled=0,phase='profile',balance=?,coins=?,
                seen=?,status=? WHERE id=? AND job='onboard'""",
            (*counters, now(), text, pid),
        )
        db.setups.pop(pid)
        db.views.pop(pid, None)
        db.log(f"Телефон {db.phone(pid)['display_number']} · профиль игры проверен")


def _help(run):
    return MANUAL_STORE if run.stage in (CHECK, STORE, DOWNLOAD) else MANUAL_GAME


def _send(port, run, stage, frame, point=None):
    if not _owns(port, run):
        return
    if (
        time.monotonic() - port.last > 6
        or time.monotonic() - port.control.last_action < 2.1
    ):
        run.previous = None
        return
    # Retire the previous observation before sending. A lost acknowledgement
    # must lead to a manual check, never an automatic second tap.
    _status(port, run, stage)
    if not _owns(port, run):
        return
    try:
        if stage == STORE:
            port.control.open_play_page(port.s)
        else:
            action = (
                {"action": "start", "package": services.DURAK_PACKAGE}
                if point is None
                else {
                    "action": "tap",
                    "x": point[0],
                    "y": point[1],
                }
            )
            port.control.action(
                port.s, {"confirm": True, "frame": frame["frame"], **action}
            )
    except Exception:  # noqa: BLE001 - command may have reached the phone
        _status(port, run, "Нет подтверждения от VSPhone. " + _help(run), wait=True)


def _profile_tab(im, g):
    return g["phase"] in ("open", "private", "setup") and vision.profile_tab_visible(
        vision.ocr(im)
    )


def _observe(port, run, frame, im, g):
    from live_phone import PROFILE_TAB, _counters

    if g["phase"] == "table":
        _status(
            port,
            run,
            "На экране игровой стол. Закончите партию и откройте профиль.",
            wait=True,
        )
        return
    if run.stage != STORE and g["phase"] == "profile":
        counters = _counters(g)
        if run.stage != PROFILE:
            _status(port, run, PROFILE)
        if counters is not None and run.previous == counters:
            _finish(port, run, counters)
        else:
            run.previous = counters
        return

    if run.stage == STORE:
        label, point = play_screen.recognize(im, "store")
    elif _profile_tab(im, g):
        label, point = "profile", PROFILE_TAB
    else:
        label, point = play_screen.recognize(im, "game")

    prior, run.previous = run.previous, None
    if label in ("manual", "unsupported"):
        _status(
            port, run, UNSUPPORTED if label == "unsupported" else _help(run), wait=True
        )
    elif label == "downloading" and run.stage == STORE:
        _status(port, run, DOWNLOAD)
    elif point:
        target = {
            (STORE, "install"): DOWNLOAD,
            (GAME, "google"): AUTH,
            (GAME, "profile"): PROFILE,
            (AUTH, "profile"): PROFILE,
        }.get((run.stage, label))
        if not target:
            return
        if (
            prior
            and prior[0] == label
            and max(abs(prior[1] - point[0]), abs(prior[2] - point[1])) <= 14
        ):
            _send(port, run, target, frame, point)
        else:
            run.previous = (label, *point)


def _advance(port, run):
    if "task" in port.s:
        result = port.control.task(port.s)
        if result["pending"]:
            return
        if not result["done"]:
            _status(port, run, "Проверьте результат команды. " + _help(run), wait=True)
            return
        run.since = time.monotonic()
        if not _owns(port, run):
            return
    if time.monotonic() - run.since > (240 if run.stage == DOWNLOAD else 38):
        reason = {
            STORE: STORE_TIMEOUT,
            DOWNLOAD: DOWNLOAD_TIMEOUT,
            PROFILE: PROFILE_TIMEOUT,
        }.get(run.stage, _help(run))
        _status(port, run, reason, wait=True)
        return
    if run.stage in (CHECK, DOWNLOAD):
        apps = port.control.apps(port.s)
        installed = any(app["package"] == services.DURAK_PACKAGE for app in apps)
        if not installed and services.DURAK_PACKAGE in port.s.get("installing", ()):
            if run.stage == CHECK:
                _status(port, run, DOWNLOAD)
            return
        if not installed and run.stage == DOWNLOAD:
            # Play can require an account or approval *after* Install. Never
            # approve this and never tap Install again while polling packages.
            if _owns(port, run):
                _, im, _ = port._capture()
                label, _ = play_screen.recognize(im, "store")
                if label in ("manual", "unsupported"):
                    _status(
                        port,
                        run,
                        UNSUPPORTED if label == "unsupported" else MANUAL_STORE,
                        wait=True,
                    )
            return
        if not _owns(port, run):
            return
        frame, im, g = port._capture()
        if not _owns(port, run):
            return
        if g["phase"] == "table":
            _status(port, run, "Сначала завершите партию на телефоне.", wait=True)
        elif not installed:
            if run.resuming:
                # The owner may have opened the Play listing on a device
                # where VSPhone does not accept a direct market intent.
                label, point = play_screen.recognize(im, "store")
                if label in ("manual", "unsupported"):
                    _status(
                        port,
                        run,
                        UNSUPPORTED if label == "unsupported" else MANUAL_STORE,
                        wait=True,
                    )
                    return
                if label == "downloading":
                    _status(port, run, DOWNLOAD)
                    return
                if label == "install" and point:
                    _status(port, run, STORE)
                    run.previous = (label, *point)
                    return
            _send(port, run, STORE, frame)
        elif run.stage == CHECK and (g["phase"] == "profile" or _profile_tab(im, g)):
            _status(port, run, GAME)
            if g["phase"] == "profile":
                _observe(port, run, frame, im, g)
        else:
            _send(port, run, GAME, frame)
    else:
        frame, im, g = port._capture()
        if _owns(port, run):
            _observe(port, run, frame, im, g)


def tick(port):
    """Called under this phone's port.lock, never holding db.lock across I/O."""
    with port.db.lock:
        run = port.db.setups.get(port.pid)
        if not run or not _owns(port, run):
            return
    try:
        _advance(port, run)
        run.failures = 0
    except vsphone.UnsupportedScreen:
        _status(
            port,
            run,
            "Не удалось адаптировать экран. Откройте телефон вертикально, дождитесь загрузки и нажмите «Продолжить».",
            wait=True,
        )
    except (services.TemporaryError, vsphone.Temporary):
        run.previous = None
        run.failures += 1
        if run.failures >= 5:
            _status(
                port,
                run,
                "Нет связи с телефоном. Проверьте VSPhone и продолжите.",
                wait=True,
            )
    except Exception as exc:  # noqa: BLE001 - never log images, OCR or upstream error details
        port.db.log("Настройка Google Play · " + type(exc).__name__)
        _status(port, run, "Проверьте экран и доступ VSPhone. " + _help(run), wait=True)
