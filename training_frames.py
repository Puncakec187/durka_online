"""Private, explicitly armed batch of native gameplay images for local training."""

import argparse
import hashlib
import io
import json
import os
import queue
import re
import secrets
import shutil
import threading
import time
from collections import Counter
from pathlib import Path

from PIL import Image

FREE_RESERVE = 2 * 1024**3
ACTIONS = ("lead", "take", "done", "pass", "wait")


def base():
    folder = (
        Path(os.environ["LOCALAPPDATA"])
        if os.name == "nt"
        else Path.home() / ".local" / "share"
    )
    return folder / "Trefa" / "training"


def project(data):
    return hashlib.sha256(
        os.path.normcase(str(Path(data).resolve())).encode()
    ).hexdigest()[:20]


def write_file(path, data):
    temp = path.with_name("." + path.name + ".part")
    try:
        temp.write_bytes(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    write_file(path, json.dumps(value, ensure_ascii=False, sort_keys=True).encode())


def settings(root):
    try:
        result = json.loads((root / "batch.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not re.fullmatch(r"batch-\d{10}-[a-f0-9]{8}", result["folder"]):
        raise ValueError("Invalid training batch")
    return result


def arm(root, identity):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    old = settings(root)
    if old and old["enabled"]:
        raise ValueError("Сбор уже включён. Для новой серии сначала выполните stop.")
    started_ns = time.time_ns()
    name = f"batch-{started_ns // 10**9}-{secrets.token_hex(4)}"
    (root / name).mkdir(mode=0o700)
    cfg = {
        "folder": name,
        "project": identity,
        "enabled": True,
        "started_ns": started_ns,
    }
    write_json(root / "batch.json", cfg)
    return cfg


def disarm(root):
    cfg = settings(root)
    if cfg:
        write_json(root / "batch.json", dict(cfg, enabled=False))


def play_surface(image):
    """Unknown OCR is allowed only with matching felt, footer and tool icons."""
    import table_view as tv

    cv, np = tv.cv, tv.np
    frame = cv.resize(
        np.asarray(image.convert("RGB")), (486, 999), interpolation=cv.INTER_AREA
    )
    frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
    footer = tv._footer(frame)
    if footer is None or not 730 <= footer <= 910:
        return False
    if (frame[footer + 8 : footer + 90, :185].min(2) > 172).mean() < 0.72:
        return False
    b, g, r = cv.split(frame[150 : footer - 205, 72:414])
    if (cv.subtract(cv.max(b, g), r) > 42).mean() < 0.24:
        return False
    red, _ = tv._masks(frame)
    return (
        all(
            red[footer + 8 : footer + 82, x : x + 41].sum() >= 70
            for x in (301, 370, 438)
        )
        and tv._button(red, footer) in ACTIONS
    )


def code(c):
    return c if isinstance(c, str) and re.fullmatch(r"[6789TJQKA][CDHS]", c) else "??"


def metadata(game, expected):
    return {
        "phase": game["phase"],
        "action": game.get("action") if game.get("action") in ACTIONS else None,
        "uncertain": game.get("phase") != "table" or bool(game.get("uncertain")),
        "hand": [code(c) for c in (game.get("hand") or [])[:36]],
        "piles": [
            [code(c) if c else None for c in pair[:2]]
            for pair in (game.get("piles") or [])[:6]
        ],
        "expected": sorted(code(c) for c in expected) if expected is not None else None,
        "trump": game.get("trump")
        if game.get("trump") in ("C", "D", "H", "S")
        else None,
    }


class Capture:
    """Single bounded queue for all phones. No disk or image processing on a game thread."""

    def __init__(self, root, identity):
        self.root = Path(root)
        self.identity = identity
        self.queue = queue.Queue(maxsize=32)
        self.stop = threading.Event()
        self.counters = Counter()
        self.folder = None
        self.worker = threading.Thread(
            target=self._run, daemon=True, name="Trefa-training"
        )
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=5)

    def offer(self, phone, stage, source, game, expected=None):
        if self.stop.is_set() or not isinstance(source, bytes) or not source:
            return
        if (
            stage not in ("playing", "await_deal")
            or phone["job"] != "farm"
            or phone["oid"]
            or not phone["started"]
            or phone["guard"]
            or not phone["enabled"]
        ):
            return
        phase = game.get("phase")
        if phase == "table":
            if game.get("action") not in ACTIONS:
                return
            if (
                stage == "await_deal"
                and game.get("action") == "wait"
                and not game.get("hand")
            ):
                return
        elif phase != "unknown" or stage != "playing":
            return
        record = metadata(game, expected)
        record.update(
            phone=int(phone["id"]),
            game_started=int(phone["started"]),
            captured_ns=time.time_ns(),
        )
        try:
            self.queue.put_nowait((source, record))
        except queue.Full:
            self.counters["dropped"] += 1

    def _run(self):
        while not self.stop.is_set() or not self.queue.empty():
            try:
                source, record = self.queue.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                self._save(source, record)
            except Exception as exc:  # noqa: BLE001 - never stop capture on a corrupt image
                self.counters["errors"] += 1
                self.counters["last_error"] = type(exc).__name__
            finally:
                try:
                    if self.folder:
                        write_json(self.folder / "status.json", dict(self.counters))
                except OSError:
                    pass
                self.queue.task_done()
                del source

    def _save(self, source, record):
        cfg = settings(self.root)
        if (
            not cfg
            or cfg["project"] != self.identity
            or not cfg["enabled"]
            # Old batches have the start time in the directory name only.
            or record["captured_ns"]
            < cfg.get("started_ns", int(cfg["folder"].split("-")[1]) * 10**9)
        ):
            self.folder = None
            return
        folder = self.root / cfg["folder"]
        if folder != self.folder:
            self.counters = Counter()
            self.folder = folder
        game = f"p{record['phone']}-{record['game_started']}"
        if shutil.disk_usage(folder).free < FREE_RESERVE + len(source) + 4096:
            self.counters["low_space"] += 1
            return
        with Image.open(io.BytesIO(source), formats=("JPEG", "PNG")) as im:
            if im.width < 360 or not 1.7 <= im.height / im.width <= 2.45:
                return
            if record["phase"] == "unknown" and not play_surface(im):
                return
            extension = ".jpg" if im.format == "JPEG" else ".png"
            record.update(width=im.width, height=im.height)
        dest = folder / game
        dest.mkdir(mode=0o700, exist_ok=True)
        prefix = str(record["captured_ns"]) + "-" + secrets.token_hex(3)
        image = dest / (prefix + extension)
        info = dest / (prefix + ".json")
        record.update(
            version=1, image=image.name, sha256=hashlib.sha256(source).hexdigest()
        )
        write_file(image, source)
        write_json(info, record)
        self.counters["written"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("start", "stop", "status"))
    args = parser.parse_args()
    root = base()
    if args.command == "start":
        arm(root, project(Path(__file__).parent / "data"))
    if args.command == "stop":
        disarm(root)
    cfg = settings(root)
    if not cfg:
        print("Сбор выключен")
        return
    folder = root / cfg["folder"]
    games = frames = 0
    for game in folder.glob("p*-*"):
        count = sum(1 for _ in game.glob("*.json"))
        games += int(count > 0)
        frames += count
    state = "включён без лимита" if cfg["enabled"] else "выключен"
    print(f"Сбор {state}. Партий {games}. Кадров {frames}.")
    if cfg["enabled"] and shutil.disk_usage(folder).free <= FREE_RESERVE:
        print("Мало места. Запись возобновится автоматически после освобождения диска.")
    print(folder)
    status = folder / "status.json"
    if status.exists():
        counters = json.loads(status.read_text(encoding="utf-8"))
        for key in ("dropped", "errors", "last_error", "low_space"):
            if counters.get(key):
                print(key, counters[key])


if __name__ == "__main__":
    main()
