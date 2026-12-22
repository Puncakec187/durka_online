"""Трефа · local operator console, Python 3.10+ standard library."""

import argparse
import json
import os
import secrets
import sqlite3
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import accounts
import services
import vsphone
from engine import Store
from vault import VaultError, WindowsVault

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
PUBLIC = {
    "/": "index.html",
    "/style.css": "style.css",
    "/view.js": "view.js",
    "/phone.js": "phone.js",
    "/mark.svg": "mark.svg",
}


def handler(store, health, operations=None):
    token = secrets.token_urlsafe(32)
    calls = threading.Lock()
    last = {}
    phone = vsphone.Controller(services.vs_request, services.phones)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, data, mime="application/json; charset=utf-8"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'",
            )
            if mime.startswith("text/csv"):
                self.send_header("Content-Disposition", 'attachment; filename="trefa-demo.csv"')
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            host = f"127.0.0.1:{self.server.server_port}"
            return (
                self.headers.get("Host") == host
                and self.headers.get("Origin", "http://" + host) == "http://" + host
                and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none")
            )

        def do_GET(self):
            if not self.allowed():
                return self.send(403, {})
            url = urlsplit(self.path)
            if url.path in PUBLIC:
                file = WEB / PUBLIC[url.path]
                data = file.read_bytes()
                if url.path == "/":
                    data = data.replace(b"{{TOKEN}}", token.encode())
                return self.send(
                    200,
                    data,
                    {
                        ".html": "text/html; charset=utf-8",
                        ".css": "text/css",
                        ".js": "text/javascript",
                        ".svg": "image/svg+xml",
                    }[file.suffix],
                )
            if self.headers.get("X-Trefa") != token:
                return self.send(403, {"error": "Обновите страницу после перезапуска"})
            if url.path == "/api/state":
                return self.send(
                    200,
                    dict(**store.snapshot(), services=services.connected(), health=health.copy()),
                )
            if url.path == "/api/thread":
                try:
                    return self.send(200, store.thread(parse_qs(url.query)["id"][0]))
                except (KeyError, ValueError):
                    return self.send(404, {"error": "Заказ не найден"})
            if url.path == "/api/export":
                return self.send(200, store.export(), "text/csv; charset=utf-8")
            self.send(404, {})

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-Trefa") != token:
                return self.send(403, {"error": "Обновите страницу"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192 or self.headers.get_content_type() != "application/json":
                    return self.send(400, {"error": "Некорректный запрос"})
                p = json.loads(self.rfile.read(size))
                if not isinstance(p, dict):
                    raise TypeError
                path = self.path
                result = {"ok": True}
                if path == "/api/shutdown" and p.get("confirm") is True:
                    self.send(200, result)
                    self.server.shutdown()
                    return
                if path == "/api/order":
                    result["id"] = store.create(
                        p["amount"], p["buyer"], p["key"], p.get("auto") is True
                    )
                elif path == "/api/reply":
                    store.reply(p["id"], p["text"], p["key"])
                elif path == "/api/control":
                    store.control(p["action"], p)
                elif path in (
                    "/api/catalog",
                    "/api/phones",
                    "/api/sales",
                    "/api/phone/frame",
                    "/api/phone/action",
                    "/api/phone/apps",
                    "/api/phone/task",
                ):
                    if not path.startswith("/api/phone/"):
                        with calls:
                            stamp = time.monotonic()
                            if stamp - last.get(path, -100) < 10:
                                raise services.TemporaryError("Повторите запрос через 10 секунд")
                            last[path] = stamp
                    try:
                        if path == "/api/catalog":
                            result = services.catalog(services.vs_request("getCloudGoodList"))
                        elif path == "/api/sales":
                            result = services.sales()
                        elif path == "/api/phone/action" and operations is not None:
                            result = operations.manual_action(phone, p)
                        elif path == "/api/phone/frame" and operations is not None:
                            if operations.setup_reserved(phone, p):
                                raise services.ExternalError("Во время настройки экран доступен только в VSPhone.")
                            result = phone.handle("frame", p)
                        else:
                            result = phone.handle(path.rsplit("/", 1)[-1], p)
                    except services.ExternalError:
                        raise
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        AttributeError,
                        OSError,
                        OverflowError,
                    ):
                        raise services.ExternalError(
                            "Не удалось распознать ответ сервиса"
                        ) from None
                else:
                    return self.send(404, {})
                self.send(200, result)
            except services.ExternalError as exc:
                self.send(502, {"error": str(exc), "retryable": isinstance(exc, services.TemporaryError)})
            except vsphone.PhoneError as exc:
                self.send(409, {
                    "error": str(exc),
                    "retryable": isinstance(exc, vsphone.Temporary),
                    "not_sent": isinstance(exc, vsphone.BeforeDispatch),
                })
            except (TypeError, KeyError, json.JSONDecodeError, UnicodeError, OverflowError):
                self.send(400, {"error": "Проверьте параметры запроса"})
            except ValueError as exc:
                self.send(400, {"error": str(exc)})
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass
            except (sqlite3.Error, OSError):
                self.send(500, {"error": "Операция не выполнена. Проверьте состояние базы."})

    return Handler


def worker(store, stop, health):
    while not stop.wait(2):
        try:
            store.tick()
            health.pop("error", None)
        except Exception as exc:  # noqa: BLE001 - stop on any unexpected worker failure
            print("Ошибка фонового цикла", type(exc).__name__, flush=True)
            health["error"] = "Сбой обработки. Работа приостановлена, проверьте доступ к базе."
            try:
                store.control("running", {"enabled": False})
            except (sqlite3.Error, OSError):
                return
            return


def ask_vsphone(vault=None):
    print("Трефа · VSPhone · ручное управление. Аренда и продление недоступны.")
    print("Откройте cloud.vsphone.com → Автоматизация (Developer) → API.")
    saved = None
    if vault is not None:
        print("После успешной проверки ключи VSPhone сохраняются в Windows для Connect.cmd.")
        try:
            saved = accounts.load(vault, "VSPhone")
        except VaultError as exc:
            print(f"VSPhone · {exc} Запись не будет изменена.")
            vault = None
    print("Ввод скрыт. Enter без ключа завершает запуск.")
    while True:
        if saved:
            print("VSPhone · ключи загружены из Windows.")
        values = saved or accounts.prompt("VSPhone")
        if not values:
            return False
        services.KEYS.update(values)
        print("Проверяю доступ к каталогу тарифов…", flush=True)
        try:
            services.vs_request("getCloudGoodList")
        except services.ExternalError as exc:
            print(str(exc))
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            print("Не удалось прочитать ответ VSPhone. Проверьте соединение.")
        else:
            if not saved:
                accounts.remember(vault, "VSPhone", values)
            print("VSPhone подключён. Каталог тарифов доступен.")
            return True
        services.KEYS.clear()
        saved = None
        print("Введите ключи заново или нажмите Enter для выхода без изменений.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Ignore credentials (default)")
    mode.add_argument("--connect", action="store_true", help="Load or set up saved connections")
    mode.add_argument("--vsphone", action="store_true", help="Verify VSPhone catalog access only")
    mode.add_argument("--keys", action="store_true", help="Manage saved credentials in Windows")
    mode.add_argument(
        "--session", action="store_true", help="Prompt without reading or saving credentials"
    )
    args = parser.parse_args()
    services.KEYS.clear()
    vault = None
    if args.connect or args.vsphone or args.keys:
        try:
            vault = WindowsVault()
        except VaultError as exc:
            if args.keys:
                raise SystemExit(str(exc)) from None
            print(f"{exc} Ключи будут доступны только до выхода.")
    if args.keys:
        accounts.manage(vault)
        return
    stop = threading.Event()
    health = {}
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), BaseHTTPRequestHandler, bind_and_activate=False
    ) as server:
        server.allow_reuse_address = False
        try:
            server.server_bind()
        except OSError:
            raise SystemExit(
                "Порт занят. Закройте второй экземпляр или выберите другой порт через --port."
            )
        args.data.mkdir(parents=True, exist_ok=True)
        guard = (args.data / "instance.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                guard.seek(0)
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit("Эта база уже используется другой копией Трефы.")
        if args.vsphone and not ask_vsphone(vault):
            guard.close()
            return
        if args.connect or args.session:
            services.KEYS.update(accounts.connect(vault))
        store = Store(args.data / "simulation.sqlite3")
        operations = None
        if args.connect or args.session:
            import live
            from card_vision import runtime

            # Load the fan locator and classifier before the first live hand.
            health["vision_at_start"] = runtime.cards.run(lambda model: model.version) or "classic"
            operations = live.Live(args.data / "live.sqlite3")
            import training_frames

            operations.training_frames = training_frames.Capture(
                training_frames.base(), training_frames.project(args.data)
            )
            health["live"] = operations.summary()
        server.RequestHandlerClass = handler(store, health, operations)
        server.server_activate()
        url = f"http://127.0.0.1:{server.server_port}/"
        if args.vsphone:
            url += "#cloud"
        print(f"Трефа · Панель {url}\nДля выхода нажмите Ctrl+C в этом окне.", flush=True)
        threading.Thread(target=worker, args=(store, stop, health), daemon=True).start()
        if operations is not None:
            threading.Thread(
                target=live.run, args=(operations, stop, health), daemon=True
            ).start()
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            if operations is not None:
                operations.training_frames.close()
            store.control("running", {"enabled": False})
            guard.close()


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nВвод прерван.")
