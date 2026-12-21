"""Bounded VSPhone trial. Use only from the ordinary 100-credit Create screen."""

import argparse
import base64
import io
import json
import re
import sqlite3
import time
import urllib.request
from functools import cached_property
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
from PIL import Image

import live_turns as vision
import phone_link
import strategy
import table_view
import vsphone
from live import TRIAL_STATUS, now
from live_market import STAKES

STAKE = min(STAKES)
BASE = "http://127.0.0.1:8765"
RUN = TRIAL_STATUS


class Stop(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Stop(message)


def settle(db, pid, before, after, seen, seconds=0):
    """Book a verified change exactly once, including trials interrupted during play."""
    delta = after - before
    require(-100 <= delta <= 100 and delta != 0, "Неясное изменение баланса")
    note = f"Пробная партия · {delta:+d} кр. · баланс {after}"
    with db:
        c = db.execute(
            """UPDATE phones SET status=?,guard=0,job='',stake=0,baseline=NULL,started=NULL,
                opponent='',balance=?,seen=?,phase='profile'
                WHERE id=? AND enabled=0 AND job='farm' AND oid='' AND stake=100
                  AND guard=1 AND baseline=? AND status IN (?,?,?)""",
            (
                note,
                after,
                seen,
                pid,
                before,
                RUN,
                "Проверьте стол перед продолжением",
                "Сверка баланса после разовой партии",
            ),
        )
        require(c.rowcount == 1, "Партия уже учтена или состояние изменилось")
        db.execute(
            "INSERT INTO games(phone,ts,seconds,delta,opponent,oid) VALUES(?,?,?,?,'','')",
            (pid, seen, seconds, delta),
        )
        db.execute("INSERT INTO logs(ts,note) VALUES(?,?)", (now(), note))
    print(note, flush=True)


def setup_ok(im, game, words):
    return (
        STAKE == 100
        and vision.public_stake(im, game, words) == STAKE
        and vision.text_at(words, 748, 146, 161, 133) == "100"
    )


profile_tab_visible = vision.profile_tab_visible


def board(im):
    """Only keep the play area and the action label for diagnostics."""
    region = im.crop((0, 410, 1080, 1970)).resize((378, 546))
    footer = im.crop((0, 1980, 409, 2210)).resize((143, 80))
    canvas = Image.new("RGB", (378, 626), "#282f38")
    canvas.paste(region)
    canvas.paste(footer, (0, 546))
    buf = io.BytesIO()
    canvas.save(buf, "JPEG", quality=78)
    print("!IMG!" + base64.b64encode(buf.getvalue()).decode() + "!", flush=True)


def landmarks(im):
    data = table_view.cv.resize(
        np.asarray(im), (486, 999), interpolation=table_view.cv.INTER_AREA
    )
    red, black = table_view._masks(data[:, :, ::-1].copy())
    # The VSPhone display has no bottom navigation bar in the game.
    felt = data[160:610, 70:415].astype(int)
    valid = ((felt[:, :, 1:].max(2) - felt[:, :, 0]) > 38).mean() > 0.26
    valid &= (data[905:985, :180].min(axis=2) > 166).mean() > 0.68
    valid &= all(red[903:991, x : x + 41].sum() > 59 for x in (301, 370, 438))
    return bool(valid), table_view._button(red, 899), (red, black)


def move(game, im, *, scan=None):
    valid, label, masks = landmarks(im) if scan is None else scan
    if not valid or label in ("unknown", "wait", "ready"):
        return None
    if game and game["phase"] == "table" and game["action"] == label:
        result = vision.turn(game)
        if result or not game.get("uncertain", True):
            return result
    # A button alone says nothing about the cards we could add or cover.
    if label == "lead" and not (game or {}).get("piles"):
        hand = table_view._read_hand(masks, 899)
        if hand:
            x, y, _ = hand[0]
            return (round((x + 14) / 0.45), round((y + 54) / 0.45), 540, 940)
        left = table_view.first_visible_card(im)
        if left:
            return (*left, 540, 940)
    return None


class SingleGame:
    locked = False

    @cached_property
    def link(self):
        return phone_link.Link(
            lambda: self.verify(self.locked, wait=False),
            lambda text: print(text, flush=True),
        )

    def __init__(self, suffix, balance):
        self.open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
        with self.open(BASE + "/", timeout=4) as res:
            self.token = re.search('name="trefa" content="(.+?)"', res.read().decode())[
                1
            ]
        self.db = sqlite3.connect(
            Path(__file__).parent / "data" / "live.sqlite3", timeout=5
        )
        self.db.row_factory = sqlite3.Row
        p = self.db.execute(
            "SELECT * FROM phones WHERE suffix=?", ("…" + suffix,)
        ).fetchall()
        require(
            len(p) == 1 and not (p[0]["enabled"] or p[0]["job"] or p[0]["guard"]),
            "Устройство занято",
        )
        self.pid = p[0]["id"]
        self.key = p[0]["key"]
        self.initial = balance
        self.last = 0
        self.frame_time = 0
        self.capture_started = -10
        self.created = False
        self.locked = False
        self.ready = False
        self.back_sent = False
        self.dealt = False
        self.started = 0
        self.actions = 0
        self.nframes = 0
        self.captured = set()
        phones = self.link.read(lambda: self.call("phones"), minimum=10.1)
        require(
            len(phones) == 1 and phones[0]["code"] == "…" + suffix,
            "Нужен один подтверждённый телефон",
        )
        self.ref = phones[0]["ref"]
        self.verify(False)

    def verify(self, locked=True, *, wait=True):
        cfg = {
            r[0]: json.loads(r[1])
            for r in self.db.execute("SELECT k,value FROM options")
        }
        require(
            not any(cfg.get(k) for k in ("farm", "chat", "delivery")),
            "Активен другой режим",
        )
        require(
            cfg.get("low", 100) == cfg.get("high", 100) == STAKE == 100,
            "Настройки ставки изменены",
        )
        require(
            not self.db.execute("SELECT 1 FROM orders WHERE state='paid'").fetchone(),
            "Есть оплаченный заказ",
        )
        p = self.db.execute("SELECT * FROM phones WHERE id=?", (self.pid,)).fetchone()
        require(
            p and p["key"] == self.key and not p["enabled"] and not p["oid"],
            "Статус устройства изменился",
        )
        require(self.initial - STAKE >= cfg.get("reserve", 0), "Достигнут резерв")
        if locked:
            require(
                p["guard"]
                and p["status"] == RUN
                and p["job"] == "farm"
                and p["stake"] == STAKE
                and p["baseline"] == self.initial,
                "Ручная остановка или перезапуск",
            )
        else:
            require(not p["guard"] and not p["job"], "Устройство занято")
        if not p["online"] and wait:
            self.link.online()
        return bool(p["online"])

    def call(self, op, **params):
        req = urllib.request.Request(
            BASE + "/api/" + op,
            json.dumps(params).encode(),
            {"X-Trefa": self.token, "Content-Type": "application/json"},
        )
        with self.open(req, timeout=16) as res:
            return json.load(res)

    def wait_task(self, *, card_drag=False):
        return self.link.wait_task(
            lambda: self.call("phone/task", ref=self.ref, reconcile=True),
            0.48,
            first=0.32 if self.dealt else None,
            card_drag=card_drag,
        )

    def frame(self):
        def capture():
            vsphone.wait_for_frame(getattr(self, "capture_started", -10))
            self.capture_started = time.monotonic()
            return self.call("phone/frame", ref=self.ref)

        v = self.link.read(capture)
        if v["pending"] and self.created and self.link.interrupted:
            # The action may have reached the server even when our request timed out.
            self.wait_task()
            v = self.link.read(capture)
        require(not v["pending"], "Команда в работе")
        raw = base64.b64decode(v["image"].split(",")[1])
        if (v["width"], v["height"]) == vsphone.REFERENCE:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            try:
                im, v["game"], v["layout"] = vsphone.local_frame(raw, v["width"], v["height"])
            except vsphone.PhoneError as exc:
                raise Stop(str(exc)) from None
        self.nframes += 1
        self.frame_time = time.monotonic()
        return v, im

    def send(self, v, pt, label):
        epoch = self.link.epoch
        self.verify()
        if label == "create":
            require(
                not self.created and not self.dealt and pt == (823, 1800),
                "Повторное создание запрещено",
            )
            require(self.locked and self.initial >= STAKE, "Нет проверенного баланса")
        elif label == "ready":
            require(
                self.created
                and not self.ready
                and not self.dealt
                and pt == (206, 2100),
                "Повторная готовность запрещена",
            )
            self.ready = True
        elif label == "back":
            require(
                self.dealt
                and self.created
                and pt == "back"
                and not self.back_sent
                and vision.finished_table(v["game"], v.get("result_words", ())),
                "Нет подтверждённого окончания партии",
            )
        elif label == "play":
            require(self.dealt, "Не было раздачи")
            if len(pt) == 4:
                require(
                    0 < pt[0] < 1080
                    and 1500 <= pt[1] < 1990
                    and 60 < pt[2] < 1020
                    and 310 < pt[3] < 1500,
                    "Ход вне стола",
                )
            else:
                require(
                    60 <= pt[0] <= 370 and 2000 <= pt[1] <= 2180, "Кнопка вне поля хода"
                )
        else:
            require(label in ("profile", "setup"), "Неизвестная команда")
        wait = self.last + 2.25 - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self.verify()
        if label == "play" and (
            epoch != self.link.epoch
            or time.monotonic() - self.frame_time >= 6
            or not self.link.confirm(v["game"])
        ):
            return False
        require(time.monotonic() - self.frame_time < 6, "Устаревший кадр")
        if label == "create":
            self.created = True
        if label == "back":
            self.back_sent = True
            args = {"action": "back"}
        else:
            args = {"x": pt[0], "y": pt[1], "action": "tap"}
            if len(pt) == 4:
                args.update(action="swipe", endX=pt[2], endY=pt[3])
            if v.get("layout"):
                args["x"], args["y"] = v["layout"].native(*pt[:2])
                if len(pt) == 4:
                    args["endX"], args["endY"] = v["layout"].native(*pt[2:])
        print("VSPhone", label, pt, flush=True)
        self.last = time.monotonic()

        def post():
            self.call(
                "phone/action", ref=self.ref, frame=v["frame"], confirm=True, **args
            )

        if label == "play":
            self.link.remember(v["game"])
        if label in ("play", "ready", "back"):
            if not self.link.dispatch(post):
                # Ready is already latched. The next frame reconciles pending work.
                return label == "ready" or self.link.previous is not None
        else:
            post()
        if self.wait_task(card_drag=label == "play" and len(pt) == 4) is False:
            v["gesture_rejected"] = True
        self.actions += int(label == "play")
        return True

    def start(self):
        v, im = self.frame()
        if v["game"]["phase"] == "setup":
            require(
                setup_ok(im, v["game"], vision.ocr(im)),
                "Не подтверждена минимальная ставка",
            )
            with self.db:
                c = self.db.execute(
                    "UPDATE phones SET guard=1, job='farm', stake=100, status=?, baseline=? WHERE id=? AND enabled=0 AND job='' AND guard=0 AND online=1",
                    (RUN, self.initial, self.pid),
                )
                require(c.rowcount == 1, "Телефон занят")
                self.locked = True
            self.send(v, (138, 2095), "profile")
            time.sleep(0.65)
            v, im = self.frame()
        else:
            raise Stop("Нужен экран настройки стола")
        require(
            v["game"]["phase"] == "profile"
            and v["game"].get("credits") == self.initial,
            "Изменился исходный баланс",
        )
        print("Профиль подтверждён", self.initial, flush=True)
        self.send(v, (940, 2097), "setup")
        time.sleep(0.65)
        for _ in range(2):
            v, im = self.frame()
            require(setup_ok(im, v["game"], vision.ocr(im)), "Настройки изменились")
        self.send(v, (823, 1800), "create")
        self.started = now()

    def loop(self, show=False):
        memory = strategy.TableMemory()
        last = None
        while now() - self.started < 750:
            self.verify()
            v, im = self.frame()
            g = v["game"]
            phase = g["phase"]
            if phase == "profile":
                print("Уже в профиле", g.get("credits"), flush=True)
                return
            scan = landmarks(im)
            valid, label, masks = scan
            if valid and phase != "table":
                attempt = table_view.read_live_table(im)
                if attempt:
                    g = attempt
                    v["game"] = g
                    phase = "table"
            memory.observe(g, epoch=self.link.epoch)
            if g.get("own_card"):
                print("Своя карта сверена по истории", g["own_card"], flush=True)
            if g.get("restored_card"):
                print("Восстановлена карта руки", g["restored_card"], flush=True)
            hand = g.get("hand", [])
            if (
                valid
                and label != "ready"
                and (
                    hand
                    or table_view._read_hand(masks, 899)
                    or (
                        label in ("lead", "take", "done", "pass")
                        and table_view.first_visible_card(im)
                    )
                )
            ):
                self.dealt = True
            print(
                "кадр",
                self.nframes,
                now() - self.started,
                "с",
                phase,
                valid,
                label,
                g.get("action"),
                hand,
                g.get("piles"),
                g.get("trump"),
                g.get("uncertain"),
                flush=True,
            )
            if not self.dealt and now() - self.started > 115:
                raise Stop("Не дождались раздачи")
            if valid and show and self.dealt and label != "ready":
                k = (
                    label
                    if phase == "table" and not g.get("uncertain")
                    else "partial-" + label
                )
                if k not in self.captured and len(self.captured) < 6:
                    board(im)
                    self.captured.add(k)
            if valid and label == "ready":
                if self.dealt:
                    print(
                        "Возврат к готовности. Повторный запуск запрещён.", flush=True
                    )
                    return
                if not self.ready and now() - self.started < 30:
                    self.send(v, (206, 2100), "ready")
                continue
            if self.actions > 110:
                raise Stop("Истекло ожидание раздачи или достигнут лимит действий")
            if not valid:
                if phase in ("setup", "profile") or vision.tab(im):
                    return
                words = vision.ocr(im)
                text = " ".join(w["s"] for w in words).casefold()
                if re.search(
                    r"побед|выиграл|проиграл|ничья|поражени|партия завершена", text
                ):
                    print("Распознан итог партии", flush=True)
                    return
                if (
                    not self.dealt
                    and not self.ready
                    and now() - self.started < 30
                    and vision.phrase(words, "Готов", (0, 1984, 427, 236))
                ):
                    self.send(v, (206, 2100), "ready")
                continue
            if not self.dealt:
                continue
            recovering = self.link.interrupted
            if not self.link.can_play(g) or memory.own.waiting:
                continue
            pt = move(g, im, scan=scan)
            if not pt:
                if (
                    label == "wait"
                    and last
                    and last[0] != "throw"
                    and not g.get("piles")
                    and not g.get("uncertain", True)
                ):
                    last = None
                if label in vision.THROW_ACTIONS:
                    print("Подкид · уточняю карты и свободное место", flush=True)
                if label == "take":
                    print(
                        "Защита · нет уверенного распознавания, жду новый кадр",
                        flush=True,
                    )
                continue
            if label in vision.THROW_ACTIONS:
                key = vision.throw_key(g)
                if last == key and not g.get("replan"):
                    continue
                new_frame, second = self.frame()
                valid2, label2, _ = landmarks(second)
                if not valid2 or label2 != label:
                    continue
                fresh = new_frame["game"]
                memory.observe(fresh, epoch=self.link.epoch)
                pt = vision.confirm_throw(g, pt, fresh)
                if not pt:
                    continue
                if len(pt) == 4:
                    card = next(
                        c for c, xy in fresh["centers"].items() if tuple(xy) == pt[:2]
                    )
                    print("Подкидываю", card, flush=True)
                else:
                    print(
                        "Бережём козырь" if fresh.get("moves") else "Нет подкида",
                        table_view.ACTIONS[label],
                        flush=True,
                    )
                if self.send(new_frame, pt, "play") is False:
                    continue
                if not self.link.interrupted:
                    memory.played(
                        fresh, pt, rejected=new_frame.get("gesture_rejected", False)
                    )
                last = key
                continue
            if label == "take" or (
                label == "lead"
                and (
                    recovering
                    or g.get("replan")
                    or not hand
                    or g.get("uncertain")
                    or g.get("restored_card")
                )
            ):
                # Never take or cover based on a single frame during an animation.
                new_frame, second = self.frame()
                second_scan = landmarks(second)
                valid2, label2, _ = second_scan
                fresh = new_frame["game"]
                memory.observe(fresh, epoch=self.link.epoch)
                if not valid2 or label2 != label:
                    continue
                if label == "take":
                    pt = vision.confirm_defence(g, pt, fresh)
                    if not pt:
                        continue
                elif (
                    g.get("restored_card")
                    or fresh.get("restored_card")
                    or g.get("replan")
                ):
                    pt = vision.confirm_lead(g, pt, fresh)
                    if not pt:
                        continue
                elif move(fresh, second, scan=second_scan) != pt:
                    continue
                v = new_frame
            key = (
                vision.defence_key(g)
                if label == "take"
                else (label, tuple(hand), g.get("trump"))
            )
            visible_cover = label == "take" and (
                g.get("cover_only") or v["game"].get("cover_only")
            )
            if key == last and not g.get("replan"):
                continue
            if self.send(v, pt, "play") is False:
                continue
            if visible_cover:
                print(
                    "Защита видимой картой",
                    table_view.cover_label(v["game"], pt),
                    flush=True,
                )
            if not self.link.interrupted:
                memory.played(v["game"], pt, rejected=v.get("gesture_rejected", False))
            last = key
        raise Stop("Истекло время проверки")

    def finish(self):
        if not self.dealt:
            return
        self.verify()
        ended = now()
        # Leave the rematch prompt once. The next frame must independently
        # establish the game list before selecting the profile.
        back_requested = False
        profile_requested = False
        deadline = time.monotonic() + 120
        previous = None
        while time.monotonic() < deadline:
            self.verify()
            v, im = self.frame()
            g = v["game"]
            credits = g.get("credits")
            valid = g["phase"] == "profile" and type(credits) is int and credits >= 0
            if valid and previous == g:
                break
            previous = g if valid else None
            if (
                not back_requested
                and not profile_requested
                and g["phase"] == "unknown"
                and not vision.tab(im)
            ):
                v["result_words"] = vision.ocr(im)
            if (
                not back_requested
                and not profile_requested
                and vision.finished_table(g, v.get("result_words", ()))
            ):
                back_requested = True
                self.send(v, "back", "back")
                continue
            if (
                not profile_requested
                and v["game"]["phase"] == "unknown"
                and vision.tab(im) == "open"
                and not landmarks(im)[0]
                and profile_tab_visible(vision.ocr(im))
            ):
                self.send(v, (138, 2095), "profile")
                profile_requested = True
            time.sleep(1.0 if profile_requested else 2.0)
        else:
            raise Stop("Требуется сверка в профиле")
        self.verify()
        settle(
            self.db, self.pid, self.initial, g["credits"], now(), ended - self.started
        )

    def run(self, show=False):
        try:
            self.start()
            self.loop(show)
            self.finish()
        finally:
            print(
                "ИТОГ",
                self.started,
                "created",
                self.created,
                "ready",
                self.ready,
                "dealt",
                self.dealt,
                "moves",
                self.actions,
                flush=True,
            )
            if self.locked and not self.created:
                with self.db:
                    self.db.execute(
                        "UPDATE phones SET guard=0,job='',status='',stake=0,baseline=NULL WHERE id=? AND status=? AND job='farm'",
                        (self.pid, RUN),
                    )
            elif self.started:
                with self.db:
                    self.db.execute(
                        "UPDATE phones SET status=?,started=? WHERE id=? AND status=? AND job='farm' AND guard=1",
                        (
                            "Сверка баланса после разовой партии"
                            if self.dealt
                            else "Проверьте стол перед продолжением",
                            self.started if self.dealt else None,
                            self.pid,
                            RUN,
                        ),
                    )
            self.db.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--phone", required=True)
    cli.add_argument("--balance", type=int, required=True)
    cli.add_argument("--one-game-100", action="store_true", required=True)
    cli.add_argument("--show-cards", action="store_true")
    args = cli.parse_args()
    try:
        SingleGame(args.phone, args.balance).run(args.show_cards)
    except (Stop, phone_link.Disconnected) as exc:
        print("Остановлено.", exc)
        raise SystemExit(2) from None
    except HTTPError as exc:
        print("Запрос отклонён. Проверьте подключение и состояние стола.", exc.code)
        raise SystemExit(2) from None
