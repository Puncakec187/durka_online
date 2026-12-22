import atexit
import base64
import io
import json
import os
import re
import subprocess
import threading
from pathlib import Path
from queue import LifoQueue

from PIL import Image, ImageChops, ImageOps, ImageStat

import opponents
import strategy
from cards import RANKS, SUITS, beats, cover_suits, visible_moves
from live import norm
from live_market import STAKES


def _start_ocr():
    ps = (
        Path(os.environ["SystemRoot"])
        / "System32"
        / "WindowsPowerShell"
        / "v1.0"
        / "powershell.exe"
    )
    return subprocess.Popen(
        [
            str(ps),
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(Path(__file__).with_name("ocr_local.ps1").resolve()),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


class _OCRWorker:
    """The local PowerShell script reads one input line per recognition."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc = self.idle = None

    def _stop(self):
        proc, self.proc = self.proc, None
        if proc is not None:
            with proc:
                if proc.poll() is None:
                    proc.kill()

    def _expire(self):
        with self.lock:
            if self.idle is threading.current_thread():
                self.idle = None
                self._stop()

    def close(self):
        with self.lock:
            if self.idle:
                self.idle.cancel()
                self.idle = None
            self._stop()

    def read(self, payload):
        # A request and its response must stay paired even with several phones.
        with self.lock:
            if self.idle:
                self.idle.cancel()
                self.idle = None
            if self.proc is None or self.proc.poll() is not None:
                self._stop()
                self.proc = _start_ocr()
            proc = self.proc
            watchdog = threading.Timer(12, proc.kill)
            watchdog.daemon = True
            watchdog.start()
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
                line = proc.stdout.readline()
                if not line.endswith(b"\n"):
                    raise ValueError("Неполный ответ Windows OCR")
                words = json.loads(line.decode("utf-8-sig"))
                if not isinstance(words, list):
                    raise TypeError("Некорректный ответ Windows OCR")
            except (OSError, ValueError, TypeError):
                self._stop()
                raise ValueError("Недоступен Windows OCR") from None
            finally:
                watchdog.cancel()
            self.idle = threading.Timer(30, self._expire)
            self.idle.daemon = True
            self.idle.start()
            return words


class _OCRPool:
    """Lease one pipe per request. Reuse a warm process for sequential frames."""

    def __init__(self, size=2):
        self.workers = [_OCRWorker() for _ in range(size)]
        self.available = LifoQueue(maxsize=size)
        for worker in self.workers:
            self.available.put(worker)

    def read(self, payload):
        worker = self.available.get()
        try:
            return worker.read(payload)
        finally:
            self.available.put(worker)

    def close(self):
        for worker in self.workers:
            worker.close()


_ocr_worker = _OCRPool()
atexit.register(_ocr_worker.close)


def ocr(im, lang="ru"):
    if lang not in ("ru", "en"):
        raise ValueError("Неизвестный язык Windows OCR")
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="PNG", compress_level=1)
    return _ocr_worker.read(lang.encode() + base64.b64encode(buf.getvalue()) + b"\r\n")


def text_at(words, x, y, w, h):
    return " ".join(
        v["s"]
        for v in sorted(words, key=lambda v: v["x"])
        if x <= v["x"] + v["w"] / 2 < x + w and y <= v["y"] + v["h"] / 2 < y + h
    ).strip()


def cash(label):
    label = (
        label.upper()
        .replace("К", "K")
        .replace("М", "M")
        .replace(",", ".")
        .replace(" ", "")
    )
    if label.endswith("KK"):
        label = label[:-2] + "M"
    return next((n for n in STAKES if label in (str(n), money_text(n))), None)


def money_text(n):
    if n >= 1000000:
        return f"{n / 1000000:g}M"
    if n >= 1000:
        return f"{n / 1000:g}K"
    return str(n)


def tab(im):
    if im.size != (1080, 2220):
        return ""
    small = im.resize((405, 833)).convert("RGB")
    if min(ImageStat.Stat(small.crop((8, 5, 85, 40))).mean) < 215:
        return ""
    for k, center in [("open", 152), ("private", 253)]:
        area = small.crop((center - 20, 763, center + 22, 807))
        if min(ImageStat.Stat(area).mean) < 172:
            r, g, b = ImageStat.Stat(area).mean
            if k == "open" and r > g + 98 and g < 147:
                return k
            if k == "private" and max(r, g, b) < 158 and abs(r - g) < 12:
                return k
    return ""


def rows(im, kind):
    if kind not in ("open", "private"):
        return []
    first = 220 if kind == "open" else 94
    height = 83.27
    canvas = Image.new("L", (1330, 1800), 255)
    count = 0
    for i in range(8):
        y = round((first + i * height) * 8 / 3)
        if y > 1970:
            break
        count += 1
        for rect, xy in [
            ((47, y - 36, 227, y + 34), (15, 210 * i + 10)),
            ((278, y - 36, 385, y + 34), (270, 210 * i + 10)),
            ((651, y - 34, 696, y + 34), (459, 210 * i + 10)),
            ((85, y - 106, 995, y - 40), (16, 210 * i + 108)),
        ]:
            block = ImageOps.invert(im.crop(rect).convert("L"))
            cut = 109 if rect[0] != 651 else 86
            block = block.point(lambda v, cut=cut: 0 if v < cut else 255)
            if rect[0] == 651:
                block = block.crop((6, 12, 39, 56)).resize((66, 75))
            canvas.paste(block, xy)
    words = ocr(canvas)
    numeric = ocr(canvas, "en")
    out = []
    for i in range(count):

        def read(x, w, i=i):
            return text_at(numeric, x, i * 210, w, 92) or text_at(
                words, x, i * 210, w, 92
            )

        user = text_at(words, 0, i * 210 + 98, 1100, 94)
        out.append(
            {
                "name": user,
                "stake": cash(read(0, 218)),
                "players": read(228, 186).replace(" ", ""),
                "deck": read(428, 143),
                "y": round((first + i * height) * 8 / 3),
            }
        )
    return out


def pick(candidates, cfg, balance, forbidden, private=None):
    if balance is None:
        return
    for row in candidates:
        if row["players"] != "1/2" or row["deck"] != "36":
            continue
        n = row["stake"]
        if (
            not n
            or balance - n < cfg["reserve"]
            or not re.fullmatch(r"[\w .-]{2,28}", row["name"])
        ):
            continue
        if private:
            if norm(row["name"]) != norm(private["nick"]) or n != private["stake"]:
                continue
        elif norm(row["name"]) in forbidden or not cfg["low"] <= n <= cfg["high"]:
            continue
        yield row


def stable_row(first, second, cfg, balance, forbidden, private=None):
    for row in pick(first, cfg, balance, forbidden, private):
        if (
            row in second
            and sum(norm(r["name"]) == norm(row["name"]) for r in second) == 1
        ):
            return row
    return None


def _valid_card(card):
    return (
        isinstance(card, str)
        and len(card) == 2
        and card[0] in RANKS
        and card[1] in SUITS
    )


def _valid_position(hand, centers, piles, trump):
    if not hand or not piles or len(piles) > 6 or trump not in tuple(SUITS):
        return False
    if not centers or not all(_valid_card(c) and centers.get(c) for c in hand):
        return False
    seen = set(hand)
    if len(seen) != len(hand) or seen != set(centers):
        return False
    for pair in piles:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        attack, cover = pair
        if not _valid_card(attack) or attack in seen:
            return False
        seen.add(attack)
        if cover is not None:
            if (
                not _valid_card(cover)
                or cover in seen
                or not beats(cover, attack, trump)
            ):
                return False
            seen.add(cover)
    return True


def _cover_plan(hand, attacks, trump):
    """Assign distinct cards to as many visible targets as possible.

    At most six targets give 64 subsets, even when the fan is large. For
    each subset keep the cheapest assignment so far, minimizing trumps
    first, then total rank. Earlier slots break ties in favor of covering
    the most constrained attacks with the lowest sufficient cards.
    """
    cards = sorted(hand, key=lambda c: (c[1] == trump, RANKS.index(c[0]), c))
    replies = {a: {c for c in cards if beats(c, a, trump)} for a in attacks}
    order = sorted(attacks, key=lambda a: (len(replies[a]), -RANKS.index(a[0]), a))
    missing = len(cards)
    plans = {0: (0, 0, (missing,) * len(order))}
    for i, card in enumerate(cards):
        slots = [j for j, a in enumerate(order) if card in replies[a]]
        if not slots:
            continue
        # Snapshot before adding this card so it cannot cover two attacks.
        for mask, (used, cost, picked) in tuple(plans.items()):
            for j in slots:
                updated = mask | (1 << j)
                if updated == mask:
                    continue
                candidate = (
                    used + (card[1] == trump),
                    cost + RANKS.index(card[0]),
                    picked[:j] + (i,) + picked[j + 1 :],
                )
                if updated not in plans or candidate < plans[updated]:
                    plans[updated] = candidate
    best = min(plans, key=lambda mask: (-mask.bit_count(), plans[mask]))
    return [(a, cards[i]) for a, i in zip(order, plans[best][2]) if i != missing]


def _defence(state):
    """Choose one legal cover. Taking requires a complete, verified position."""
    trump = state.get("trump")
    centers = state.get("centers", {})
    targets = state.get("targets", {})
    if not centers or not targets:
        return None

    hand = state.get("hand", list(centers))
    piles = state.get("piles")
    if piles is None:
        # Older callers supplied the computed targets only. These can establish
        # a legal move, never the absence of one.
        pairs = [
            (m["target"], None)
            for m in state.get("moves", [])
            if m.get("kind") == "cover"
        ]
    else:
        pairs = piles
    if not _valid_position(hand, centers, pairs, trump):
        return None
    attacks = [attack for attack, cover in pairs if cover is None]
    if not attacks or not all(targets.get(c) for c in attacks):
        return None
    if state.get("failed_covers"):
        # The previous drag settled without changing the table. Use another
        # assignment from the full plan, keeping the original trump budget.
        tried = {a for _, a in state["failed_covers"]}
        plan = _cover_plan(hand, attacks, trump)
        choices = [(a, c) for a, c in plan if a not in tried]
        if not choices:
            # With fewer replies than attacks the only cover may also be
            # legal against another target omitted from the original plan.
            choices = _cover_plan(hand, [a for a in attacks if a not in tried], trump)
            if not choices:
                return None
        attack, card = min(choices, key=lambda pair: pair[1][1] == trump)
        return (*centers[card], *targets[attack])
    if (
        len(attacks) > 1
        and piles is not None
        and not state.get("rejected_card")
        and not state.get("restored_card")
        and not state.get("restored_sources")
        and not state.get("restored_table")
        and not state.get("cover_only")
    ):
        plan = _cover_plan(hand, attacks, trump)
        if plan:
            # Only the first drag is authorized. Re-plan on a fresh board.
            attack, card = plan[0]
            return (*centers[card], *targets[attack])
    # Cover the most constrained attack first and save trumps where possible.
    choices = []
    for attack in attacks:
        options = [c for c in hand if beats(c, attack, trump)]
        if options:
            # A voluntary pickup must never rely on a restored card, an
            # alternative after rejection, or an incomplete defence.
            can_take = bool(
                len(attacks) == 1
                and piles is not None
                and state.get("button")
                and state.get("moves")
                and not state.get("restored_card")
                and not state.get("restored_sources")
                and not state.get("rejected_card")
                and not state.get("restored_table")
                and not state.get("own_card")
                and not state.get("discard_conflict")
                and not state.get("suspect_cover")
                and not state.get("corrected_attack_suit")
                and not state.get("duplicate_hand")
                and not state.get("isolated_defence")
                and not state.get("edge_defence")
            )
            if (
                can_take
                and len(pairs) == 1
                and state.get("stock_empty") is False
                and all(c[1] == trump for c in options)
                and strategy.keep_trump(
                    hand, trump, attack, state.get("discarded", ()),
                    known=state.get("opponent_known", ()),
                    held=state.get("opponent_count"),
                    style=state.get("trump_style", 0),
                    belief=state.get("opponent_belief", ()),
                )
            ):
                return tuple(state["button"])
            rejected = state.get("rejected_card")
            if rejected in options:
                # Do not burn a trump to replace a legal same-suit cover.
                alternatives = [
                    c
                    for c in options
                    if c != rejected and (c[1] != trump or rejected[1] == trump)
                ]
                options = alternatives or [rejected]
            card = strategy.plan(
                hand,
                trump,
                state.get("stock_empty") if len(attacks) == 1 else None,
                state.get("discarded", ()),
                options=options,
                defending=tuple(c for pair in pairs for c in pair if c),
                known=state.get("opponent_known", ()) if len(attacks) == 1 else (),
                held=state.get("opponent_count") if len(attacks) == 1 else None,
                style=state.get("trump_style", 0),
                belief=state.get("opponent_belief", ()),
                allow_take=can_take and state.get("stock_empty") is True,
            )
            if card is None and can_take:
                return tuple(state["button"])
            choices.append((len(options), -RANKS.index(attack[0]), attack, card))
    if choices:
        _, _, attack, card = min(choices)
        if centers.get(card):
            return (*centers[card], *targets[attack])
        return None
    if piles is not None and state.get("button") and not state.get("moves"):
        return tuple(state["button"])
    return None


THROW_ACTIONS = ("done", "pass")


def _throw_boards(state):
    """Keep ambiguous ink local to the decision. Never fill in the observed cards."""
    piles = state.get("piles")
    if not piles:
        return ()
    if not state.get("uncertain", True):
        return (tuple(map(tuple, piles)),)
    suits = state.get("throw_suits")
    if (
        state.get("action") not in THROW_ACTIONS
        or not isinstance(suits, str)
        or not suits
        or state.get("cover_only")
        or not state.get("button")
        or type(state.get("stock_empty")) is not bool
    ):
        return ()
    legal = cover_suits(state.get("hand"), piles, state.get("trump"), suits)
    if not legal or (state["action"] == "done" and any(b is None for _, b in piles)):
        return ()
    return tuple(
        tuple((a, b[0] + s if b and b[1] == "?" else b) for a, b in piles)
        for s in legal
    )


def _partial_throw(state):
    # Even when several covers fit, a move is safe if all produce the same
    # decision. This includes conserving a trump and finishing the attack.
    choices = {_throw_in({**state, "piles": board}) for board in _throw_boards(state)}
    return choices.pop() if len(choices) == 1 else None


def _throw_in(state):
    """Recompute matches from the current cards before ending an attack."""
    hand = state.get("hand")
    piles = state.get("piles")
    trump = state.get("trump")
    centers = state.get("centers", {})
    if not _valid_position(hand, centers, piles, trump):
        return None

    if state["action"] == "done" and any(b is None for _, b in piles):
        return None
    if len(piles) >= state.get("attack_limit", 6):
        return tuple(state["button"]) if state.get("button") else None
    moves = visible_moves(hand, piles, trump, state["action"])
    if not moves:
        return tuple(state["button"]) if state.get("button") else None
    options = moves[0]["cards"]
    conflict = state.get("discard_conflict")
    if conflict:
        ranks = {c[0] for pair in piles for c in pair if c and c not in conflict}
        options = [c for c in options if c[0] in ranks]
        if not options:
            return tuple(state["button"]) if state.get("button") else None
    rejected = state.get("rejected_card")
    if rejected:
        # A wrong table rank invalidates all throws of the same rank.
        options = [c for c in options if c[0] != rejected[0]]
        if not options or state["replan"] >= 2:
            return tuple(state["button"]) if state.get("button") else None
    card = strategy.throw_in(
        options,
        hand,
        trump,
        state.get("stock_empty"),
        state["action"] == "pass",
        piles=piles,
        discarded=state.get("discarded", ()),
        known=state.get("opponent_known", ()),
        held=state.get("opponent_count"),
        style=state.get("trump_style", 0),
        belief=state.get("opponent_belief", ()),
    )
    if card is None:
        return tuple(state["button"]) if state.get("button") else None
    target = state.get("throw_target", (540, 960))
    if target:
        return (*centers[card], *target)
    # A packed table can cover every safe drop point before the legal
    # limit. Finish only on a full reading with actual pile coordinates.
    # confirm_throw still requires the same decision on the next capture.
    if (
        not state.get("uncertain", True)
        and state.get("button")
        and all(state.get("targets", {}).get(a) for a, _ in piles)
    ):
        return tuple(state["button"])
    return None


def throw_key(state):
    # A suit resolving on the next frame is not a new throw opportunity.
    # Exact card compatibility is checked separately in confirm_throw.
    if state.get("pass_only"):
        # A spurious index disappearing after the tap is not a new turn.
        return (
            "throw",
            tuple(c for c in state["hand"] if c != "??"),
            tuple((a, b[0] if b and b != "??" else None) for a, b in state["piles"]),
            state["trump"],
        )
    return (
        "throw",
        tuple(state["hand"]),
        tuple((a, b[0] if b else None) for a, b in state["piles"]),
        state["trump"],
    )


def defence_key(state):
    # OCR fluctuations elsewhere in the fan are not a new attack.
    return ("take", tuple(map(tuple, state["piles"])), state["trump"])


def _consistent_hand(state, fresh):
    """A remembered face still needs the same slot on the next frame."""
    if any(state.get(k) != fresh.get(k) for k in ("replan", "rejected_card")):
        return False
    if state.get("replan") and (
        state.get("hand") != fresh.get("hand")
        or state.get("piles") != fresh.get("piles")
        or fresh.get("uncertain", True)
    ):
        return False
    for source, other in ((state, fresh), (fresh, state)):
        if not source.get("restored_sources"):
            continue
        if source.get("hand") != other.get("hand"):
            return False
        for c in source["restored_sources"]:
            a = source.get("centers", {}).get(c)
            b = other.get("centers", {}).get(c)
            if (
                not a
                or not b
                or len(a) != 2
                or len(b) != 2
                or any(abs(x - y) > 16 for x, y in zip(a, b))
            ):
                return False
    first, second = state.get("restored_card"), fresh.get("restored_card")
    if not first and not second:
        return True
    if first and second and first != second:
        return False
    card = first or second
    old = state.get("centers", {}).get(card)
    new = fresh.get("centers", {}).get(card)
    return bool(
        old
        and new
        and len(old) == len(new) == 2
        and state.get("hand") == fresh.get("hand")
        and all(abs(a - b) <= 16 for a, b in zip(old, new))
    )


def confirm_lead(state, action, fresh):
    if (
        not action
        or len(action) != 4
        or fresh.get("action") != "lead"
        or state.get("action") != "lead"
        or state.get("hand") != fresh.get("hand")
        or state.get("piles")
        or fresh.get("piles")
        or not _consistent_hand(state, fresh)
        or state.get("trump") != fresh.get("trump")
        or state.get("stock_empty") != fresh.get("stock_empty")
    ):
        return None
    if (state.get("uncertain", True) or fresh.get("uncertain", True)) and (
        not state.get("uncertain")
        or not fresh.get("uncertain")
        or not state.get("lead_cards")
        or not fresh.get("lead_cards")
        or turn(state) != action
    ):
        return None
    current = turn(fresh)
    if (
        not current
        or len(current) != 4
        or any(abs(a - b) > 16 for a, b in zip(action, current))
    ):
        return None
    old_card = [
        c for c, xy in state.get("centers", {}).items() if tuple(xy) == action[:2]
    ]
    new_card = [
        c for c, xy in fresh.get("centers", {}).items() if tuple(xy) == current[:2]
    ]
    return current if len(old_card) == 1 and old_card == new_card else None


def confirm_throw(state, action, fresh):
    """Use only the second frame's coordinates for the same decision."""
    if (
        not action
        or not _consistent_hand(state, fresh)
        or fresh.get("action") != state["action"]
        or fresh.get("stock_empty") != state.get("stock_empty")
    ):
        return None
    if (state.get("corrected_attack_suit") or fresh.get("corrected_attack_suit")) and (
        state.get("uncertain", True)
        or fresh.get("uncertain", True)
        or state.get("piles") != fresh.get("piles")
    ):
        return None
    current = turn(fresh)
    if (
        not current
        or len(current) != len(action)
        or throw_key(fresh) != throw_key(state)
        or any(abs(a - b) > 16 for a, b in zip(action, current))
    ):
        return None
    button_only = "pass_only" if state["action"] == "pass" else "done_only"
    if state.get(button_only) or fresh.get(button_only):
        # An interior mark can disappear on the next capture. A full, clear
        # reading with no moves may confirm this pair, never a cropped hand.
        pair_confirmed = state["action"] == "done" and all(
            not g.get("moves")
            and (
                not g.get("uncertain", True)
                or (g.get("rechecked_done") and g.get("done_only"))
            )
            for g in (state, fresh)
        )
        if (
            (
                not pair_confirmed
                and not (state.get(button_only) and fresh.get(button_only))
            )
            or len(action) != 2
            or turn(state) != action
            or state["hand"] != fresh["hand"]
            or state["piles"] != fresh["piles"]
        ):
            return None
    elif not set(_throw_boards(state)).intersection(_throw_boards(fresh)):
        return None
    return current


def confirm_defence(state, action, fresh):
    """Allow small OCR shifts, never a new card, target or button decision."""
    if not action or state.get("action") != "take" or fresh.get("action") != "take":
        return None
    if not _consistent_hand(state, fresh):
        return None
    if (state.get("take_only") or fresh.get("take_only")) and not (
        state.get("take_only")
        and fresh.get("take_only")
        and len(action) == 2
        and turn(state) == action
    ):
        return None
    partial = state.get("cover_only") or fresh.get("cover_only")
    if (state.get("edge_defence") or fresh.get("edge_defence")) and (
        state.get("hand") != fresh.get("hand")
        or state.get("edge_defence") != fresh.get("edge_defence")
    ):
        return None
    if (state.get("duplicate_hand") or fresh.get("duplicate_hand")) and (
        state.get("duplicate_hand") != fresh.get("duplicate_hand")
        or state.get("hand") != fresh.get("hand")
    ):
        return None
    if (state.get("isolated_defence") or fresh.get("isolated_defence")) and (
        not state.get("isolated_defence")
        or not fresh.get("isolated_defence")
        or state.get("hand") != fresh.get("hand")
    ):
        return None
    if partial:
        # A face elsewhere in the hand may resolve between reads. Require the
        # same legal drag on both frames, never convert it into a tap.
        if len(action) != 4 or turn(state) != action:
            return None
    elif state.get("hand") != fresh.get("hand") or state.get("uncertain") != fresh.get(
        "uncertain"
    ):
        return None
    for key in ("piles", "trump", "stock_empty"):
        if fresh.get(key) != state.get(key):
            return None
    current = turn(fresh)
    if not current or len(current) != len(action):
        return None
    if any(abs(a - b) > 16 for a, b in zip(action, current)):
        return None
    if len(action) == 4:
        for field, offset in (("centers", 0), ("targets", 2)):
            before = [
                c
                for c, pt in state[field].items()
                if tuple(pt) == action[offset : offset + 2]
            ]
            after = [
                c
                for c, pt in fresh[field].items()
                if tuple(pt) == current[offset : offset + 2]
            ]
            if len(before) != 1 or before != after:
                return None
    return current


def _partial_cover(state):
    """Only direct, legal drags. A partial hand cannot justify taking."""
    if (
        state.get("action") != "take"
        or not state.get("cover_only")
        or state.get("throw_suits")
    ):
        return None
    hand = state.get("hand", ())
    known = [c for c in hand if _valid_card(c)]
    if any(
        not isinstance(c, str) or not re.fullmatch(f"[{RANKS}?][{SUITS}?]", c)
        for c in hand
    ):
        return None
    piles = state.get("piles")
    centers = state.get("centers")
    trump = state.get("trump")
    repeated = state.get("duplicate_hand")
    if repeated:
        if (
            len(known) != len(hand)
            or known.count(repeated) != 2
            or any(repeated in pair for pair in piles)
            or repeated in centers
            or state.get("button")
            or state.get("isolated_defence")
        ):
            return None
        known = [c for c in known if c != repeated]
    if state.get("isolated_defence"):
        missing_attack = state.get("duplicate_defence")
        hidden = 0 if missing_attack else 1
        blocked = [pair[1 - hidden] for pair in piles if pair[hidden] == "??"]
        if (
            len(blocked) != 1
            or not _valid_card(blocked[0])
            or len(known) != len(hand)
            or blocked[0] in hand
            or sum(c == blocked[0] for pair in piles for c in pair) != 1
        ):
            return None
        piles = [pair for pair in piles if pair[hidden] != "??"]
        if missing_attack:
            singles = [a for a, b in piles if b is None]
            if (
                len(singles) != 1
                or trump not in tuple(SUITS)
                or not _valid_card(singles[0])
                or beats(blocked[0], singles[0], trump)
            ):
                return None
    if not _valid_position(known, centers, piles, trump):
        return None
    sources = state.get("cover_cards", known)
    if (
        not sources
        or (len(known) == len(hand) and "cover_cards" not in state)
        or not set(sources).issubset(known)
    ):
        return None
    targets = state.get("targets", {})
    choices = []
    for attack, cover in piles:
        if cover is not None:
            continue
        if not targets.get(attack):
            return None
        options = [
            c
            for c in sources
            if (not repeated or c[1] == attack[1]) and beats(c, attack, trump)
        ]
        for card in options:
            choices.append(
                (
                    card[1] != attack[1],
                    len(options),
                    -RANKS.index(attack[0]),
                    RANKS.index(card[0]),
                    card,
                    attack,
                )
            )
    if not choices:
        return None
    *_, card, attack = min(choices)
    if state.get("check_trump") and card[1] == trump and attack[1] != trump:
        return None
    start, end = centers[card], targets[attack]
    if (
        len(start) != 2
        or len(end) != 2
        or list(centers.values()).count(start) != 1
        or list(targets.values()).count(end) != 1
    ):
        return None
    return (*start, *end)


def _partial_lead(state):
    """An empty table permits a known card without guessing the other faces."""
    cards = state.get("lead_cards")
    hand = state.get("hand") or []
    centers = state.get("centers", {})
    trump = state.get("trump")
    if (
        not cards
        or state.get("piles") != []
        or state.get("issue") not in ("hand", "spacing")
        or trump not in tuple(SUITS)
        or not isinstance(state.get("stock_empty"), bool)
        or any(
            not _valid_card(c)
            or hand.count(c) != 1
            or not centers.get(c)
            or centers[c] != state.get("lead_check", {}).get(c)
            for c in cards
        )
    ):
        return None
    card = strategy.opening(cards, trump, state["stock_empty"])
    return (*centers[card], 540, 960)


def turn(state):
    if state.get("phase") != "table" or state.get("action") in (
        None,
        "unknown",
        "wait",
        "ready",
    ):
        return None

    if state.get("uncertain", True):
        if state.get("action") == "lead":
            return _partial_lead(state)
        if state.get("action") == "pass" and state.get("pass_only"):
            return tuple(state["pass_only"])
        if state.get("action") == "done" and state.get("done_only"):
            return tuple(state["done_only"])
        if state.get("action") == "take" and state.get("take_only"):
            if (
                state.get("issue") in ("hand", "spacing")
                and not state.get("moves")
                and not state.get("cover_only")
                and state["take_only"] == state.get("fallback_take")
            ):
                return tuple(state["take_only"])
            return None
        if state.get("action") in THROW_ACTIONS:
            return _partial_throw(state)
        return _partial_cover(state)
    if state["action"] == "take":
        return _defence(state)
    if state["action"] in THROW_ACTIONS:
        return _throw_in(state)
    if state["action"] == "lead" and not state.get("piles"):
        hand = state.get("hand")
        centers = state.get("centers", {})
        if (
            not hand
            or state.get("trump") not in tuple(SUITS)
            or not all(_valid_card(c) and centers.get(c) for c in hand)
            or len(set(hand)) != len(hand)
            or set(hand) != set(centers)
        ):
            return None
        card = strategy.plan(
            hand,
            state["trump"],
            state.get("stock_empty"),
            state.get("discarded", ()),
            known=state.get("opponent_known", ()),
            held=state.get("opponent_count"),
            style=state.get("trump_style", 0),
            belief=state.get("opponent_belief", ()),
        )
        if card == state.get("rejected_card"):
            choices = [
                c
                for c in hand
                if c != card and (c[1] != state["trump"] or card[1] == state["trump"])
            ]
            if choices:
                card = strategy.opening(
                    choices,
                    state["trump"],
                    state.get("stock_empty"),
                    state.get("discarded", ()),
                    state.get("opponent_known", ()),
                )
        return (*centers[card], 540, 960)
    return None


def phrase(words, pattern, box=(0, 0, 1080, 2220)):
    x, y, w, h = box
    match = [
        r
        for r in words
        if x <= r["x"] < x + w
        and y <= r["y"] < y + h
        and re.fullmatch(pattern, r["s"], re.IGNORECASE)
    ]
    if len(match) == 1:
        r = match[0]
        return (int(r["x"] + r["w"] / 2), int(r["y"] + r["h"] / 2))
    return None


def finished_table(game, words=()):
    """Only meaningful after this client has seen the deal."""
    if game.get("hand") or game.get("piles"):
        return False
    if game.get("phase") == "table":
        return game.get("action") == "ready"
    if game.get("phase") != "unknown":
        return False
    # Do not let a nickname, score counter, or surrender confirmation
    # trigger Back. Accept only a result in the middle of the screen.
    center = " ".join(w["s"] for w in words if 360 <= w["y"] <= 1810).casefold()
    return not re.search(r"сдаться|уверены|покинуть", center) and bool(
        re.search(
            r"\b(?:вы (?:проиграли|победили|выиграли)|ничья|партия завершена|реванш)\b",
            center,
        )
    )


def profile_tab_visible(words):
    """Only the fixed bottom tab, with adjacent labels for a known OCR typo."""
    return bool(
        phrase(words, "Профиль", (0, 2140, 245, 80))
        or (
            phrase(words, "Поофиль", (0, 2140, 245, 80))
            and phrase(words, "Открытые", (285, 2140, 225, 80))
            and phrase(words, "Приватные", (520, 2140, 280, 80))
        )
    )


def slider_handle(im):
    """Find the pale thumb, not the thin rail or the labels below it."""
    if im.size != (1080, 2220):
        return None
    area = im.crop((0, 265, 1080, 403)).convert("RGB")
    # The rail can be bright. Only the handle spans both horizontal bands.
    r, g, b = area.split()
    mask = ImageChops.darker(r, ImageChops.darker(g, b)).point(
        lambda v: 255 if v > 185 else 0
    )
    upper = mask.crop((0, 30, 1080, 48)).getbbox()
    lower = mask.crop((0, 92, 1080, 109)).getbbox()
    if not upper or not lower:
        return None
    a, b = [(box[0] + box[2]) // 2 for box in (upper, lower)]
    if abs(a - b) > 10 or not all(
        68 <= box[2] - box[0] <= 146 for box in (upper, lower)
    ):
        return None
    return (a + b) // 2


def _player_count(im):
    """The selected segment is white. Larger tables also need a red tick."""
    first = ImageStat.Stat(im.crop((102, 713, 142, 753))).mean
    counts = [2] if min(first) > 212 else []
    for players, center in enumerate((343, 540, 737, 934), 3):
        shade = ImageStat.Stat(im.crop((center - 64, 691, center + 55, 709))).mean
        if min(shade) < 225:
            continue
        mark = im.crop((center + 9, 712, center + 83, 767)).convert("RGB")
        red, green, _ = mark.split()
        if sum(ImageChops.subtract(red, green).histogram()[80:]) >= 155:
            counts.append(players)
    if len(counts) != 1 or (counts[0] != 2 and max(first) > 205):
        return None
    return counts[0]


def public_setup(im, game, words):
    """Read stake and count together. Only two-player tables may be created."""
    if game.get("phase") != "setup" or im.size != (1080, 2220):
        return None

    def mean(x, y):
        return ImageStat.Stat(im.crop((x - 20, y - 20, x + 20, y + 20))).mean

    # These are the landmarks used by the bounded one-game runner. The
    # selected amount is separate from the minimum printed below the slider.
    # Keep the verified minimum label window. Larger amounts can extend left.
    amount = cash(text_at(words, 748, 146, 161, 133))
    if amount != 100:
        amount = cash(text_at(words, 655, 146, 254, 133))
    if not (
        amount
        and text_at(words, 5, 392, 143, 83) == "100"
        and phrase(words, "Создать", (620, 1700, 392, 192))
        and max(mean(144, 1791)) < 172
        and min(mean(296, 988)) > 212
        and min(mean(688, 1002)) > 212
    ):
        return None
    thumb = slider_handle(im)
    if thumb is not None:
        # A drag can stop anywhere inside a step. Only the displayed price
        # authorizes creation, never a calculated slider position.
        index = STAKES.index(amount)
        if abs(thumb - (80 + 920 * index / (len(STAKES) - 1))) > 78:
            return None
    elif (amount == 100) != (min(mean(80, 335)) > 180 and max(mean(440, 338)) < 185):
        return None
    players = _player_count(im)
    return (amount, players) if players else None


def public_stake(im, game, words):
    setup = public_setup(im, game, words)
    return setup[0] if setup and setup[1] == 2 else None


def stake_point(words, stake):
    """Only on a verified setup. A tap never authorizes Create by itself."""
    if stake == STAKES[0]:
        return (80, 335)
    if stake not in STAKES or cash(text_at(words, 875, 392, 205, 83)) != STAKES[-1]:
        return None
    return (round(80 + 920 * STAKES.index(stake) / (len(STAKES) - 1)), 335)


def stake_gesture(im, words, stake, current, attempt):
    point = stake_point(words, stake)
    if not point:
        return None
    start = slider_handle(im)
    if start is None:
        return point if not attempt else None
    # A tap beside the thumb is acknowledged by the API but ignored by
    # the game. Aim inside a price band, then verify the new text twice.
    end = {100: 70, 250: 168, 500: 235}.get(stake, min(1000, point[0] + 30))
    if attempt:
        end = max(70, min(1000, end + (17 if current < stake else -17)))
    if abs(start - end) < 6:
        return None
    return start, 335, end, 335


def ready_label(words, box):
    """Windows OCR sometimes splits the button or mixes Cyrillic and Latin."""
    text = text_at(words, *box).casefold().translate(str.maketrans("otb", "отв"))
    if re.search(r"не\s*г|отмен|реванш|не готов", text):
        return False
    return bool(re.search(r"(?<!\w)г\s*о\s*т\s*о\s*в[!.]?(?!\w)", text))


def ready_button(im, words, game):
    """Return whether the local Ready is visible and whether it is active red."""
    box = (0, 1984, 427, 236)
    text = text_at(words, *box).casefold().replace(" ", "")
    if any(w in text for w in ("неготов", "отмен", "реванш", "выйти")):
        return False, False
    label = ready_label(words, box)
    detected = game.get("phase") == "table" and game.get("action") == "ready"
    if im is None or im.size != (1080, 2220):
        return detected or label, False
    # Read the local button independently: an empty lobby can lack both the
    # felt and the three toolbar icons required by the ordinary table reader.
    area = im.crop((12, 2006, 412, 2188)).resize((200, 91)).convert("RGB")
    pixels = (
        area.get_flattened_data()
        if hasattr(area, "get_flattened_data")
        else area.getdata()
    )
    red = sum(r > 160 and r - max(g, b) > 75 for r, g, b in pixels)
    if red >= 145 and not (detected or label):
        # A cropped pass is cheap and avoids names and other players' labels.
        local = ocr(im.crop((0, 1984, 427, 2220)))
        label = ready_label(local, (0, 0, 427, 236))
    return detected or label, red >= 145 and (detected or label)


def lobby_stakes(words):
    """Keep the price separate from a glued credit icon and the player's balance."""
    amounts = set()
    for word in words:
        if word["x"] <= 725 or word["y"] >= 146:
            continue
        value = word["s"].strip()
        amount = cash(value) or cash(value.rstrip("🟩💵¤●◉▣■"))
        if amount:
            amounts.add(amount)
    return amounts


def lobby_opponent(words):
    """Accept just one unambiguous player label in the opponent's name area."""
    labels = [
        w
        for w in words
        if 270 <= w["x"] + w["w"] / 2 < 820
        and 30 <= w["y"] + w["h"] / 2 < 330
        and not re.fullmatch(r"готов[а!]*", w["s"], re.IGNORECASE)
    ]
    # A level badge on a separate line is not part of the name.
    if any(re.search(r"[^\W\d_]", w["s"]) for w in labels):
        labels = [w for w in labels if not (
            w["s"].isdigit() and len(w["s"]) <= 3
            and all(abs(v["y"] - w["y"]) > 22 for v in labels if not v["s"].isdigit())
        )]
    if not labels or max(w["y"] for w in labels) - min(w["y"] for w in labels) > 22:
        return ""
    name = opponents.cleaned(text_at(labels, 270, 30, 550, 300))
    if not re.fullmatch(r"[\w .-]{1,28}…?", name) or not re.search(r"\w", name) or re.search(
        r"жд[её]м|ожидани|игрока|соперника|готов|пригласить|начало|реванш|ставк",
        name,
        re.IGNORECASE,
    ):
        return ""
    return name


def ready(words, p):
    active = phrase(words, "Готов", (0, 1950, 445, 270))
    if not active:
        return None
    stake = next(
        (cash(w["s"]) for w in words if w["x"] > 725 and w["y"] < 146 and cash(w["s"])),
        None,
    )
    top = text_at(words, 270, 30, 550, 300)
    name = norm(p["opponent"])
    if (
        stake == p["stake"]
        and name
        and name in [norm(w["s"]) for w in words if w["y"] < 350] + [norm(top)]
    ):
        return active
    return None


def net_winnings(words, opponent):
    # Count only an unambiguous recipient row that explicitly reports net winnings.
    hits = []
    for w in words:
        if norm(w["s"]) != norm(opponent):
            continue
        row = text_at(words, 0, max(0, w["y"] - 8), 1080, w["h"] + 16)
        found = re.fullmatch(
            re.escape(opponent)
            + r"\s+(?:чистый выигрыш|зачислено)\s*[:+]?\s*\+?([\d ]+)\s*(?:кр\.?|кредит(?:а|ов)?)?",
            row,
            re.IGNORECASE,
        )
        if found:
            hits.append(int(found[1].replace(" ", "")))
    return hits[0] if len(hits) == 1 else None
