"""Local, bounded stall reports. Never persist full frames, device keys or OCR text."""

import io
import json
import os
import tempfile
import time
import zipfile
from collections import deque
from pathlib import Path

from PIL import Image, ImageDraw

import table_snapshot
import table_view as tv

SLOTS = 20
SUCCESS_SLOTS = 12
CAPTURE_SECONDS = 2
MAX_FRAME_BYTES = 512 * 1024
FIELDS = (
    "reader",
    "trump_reader",
    "action",
    "issue",
    "uncertain",
    "hand",
    "piles",
    "trump",
    "stock_empty",
    "cover_only",
    "cover_cards",
    "duplicate_hand",
    "rechecked_done",
    "duplicate_defence",
    "rescanned",
    "faint_recheck",
    "following_cover",
    "corrected_attack_suit",
    "verified_fan",
    "restored_table",
    "restored_card",
    "own_card",
    "isolated_defence",
    "edge_defence",
    "rejected_card",
    "failed_covers",
    "fallback_take",
    "replan",
    "check_trump",
    "pass_only",
    "done_only",
    "take_only",
    "attack_limit",
    "lead_cards",
    "settled_turn",
    "moves",
    "centers",
    "targets",
    "button",
    "throw_target",
)


def summary(state):
    return {key: state[key] for key in FIELDS if key in state}


def card_map(image, trace):
    """Draw outlines and thresholded index strokes only. Exclude both player areas."""
    cv, np = tv.cv, tv.np
    height = round(image.height * 486 / image.width)
    f = cv.resize(
        np.asarray(image.convert("RGB")), (486, height), interpolation=cv.INTER_AREA
    )
    red, black = tv._masks(cv.cvtColor(f, cv.COLOR_RGB2BGR))
    footer = trace["footer"]
    out = Image.new("RGB", (486, footer), "#162838")
    draw = ImageDraw.Draw(out)
    for box in trace["outlines"]:
        x, y, w, h = box["rect"]
        draw.rectangle((x, y, x + w - 1, y + h - 1), outline="#4bb9c6", width=2)
    for group in ("board", "fan"):
        for x, y, code in trace[group]:
            # Never copy RGB pixels. Limit source to a single index inside
            # the table or the upper fan, away from the account toolbar.
            if not (
                45 <= x <= 430 and 171 <= y <= min(600, footer - 270)
                if group == "board"
                else 0 <= x <= 456 and footer - 240 <= y <= footer - 90
            ):
                continue
            width = 25 if code.startswith("T") else 17
            r, b = (m[y : y + 64, x : x + width] for m in (red, black))
            tile = np.full((*r.shape, 3), 245, np.uint8)
            tile[b != 0] = (27, 31, 42)
            tile[r != 0] = (210, 36, 49)
            out.paste(Image.fromarray(tile), (x, y))
            draw.text((x, y - 13), code, fill="#ffcc66" if "?" in code else "white")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()


def scans(image):
    readings = {}
    png = None
    if image is None or tv.cv is None:
        return readings, png
    for name, mode, ink in (
        ("primary", tv.cv.INTER_AREA, 0),
        ("linear", tv.cv.INTER_LINEAR, 8),
        ("lanczos", tv.cv.INTER_LANCZOS4, 12),
    ):
        trace = {}
        if name == "primary":
            state = tv.read_live_table(image, trace=trace)
        else:
            state = tv.read_table(image, interpolation=mode, ink_margin=ink, trace=trace)
        if state and state.get("phase") == "table" and "outlines" in trace:
            readings[name] = {"state": summary(state), "geometry": trace}
            if name == "primary" and state.get("action") in (
                "take",
                "lead",
                "done",
                "pass",
            ):
                png = card_map(image, trace)
    return readings, png


def _append_frame(report, images, frame, stage):
    _stamp, entry, png = frame
    frames = report["frames"]
    if len(frames) >= 12 or (frames and frames[-1]["seq"] >= entry["seq"]):
        return False
    row = dict(entry, stage=stage)
    if png:
        name = f"frame-{len(frames) + 1:02d}.png"
        row["image"] = name
        images[name] = png
    frames.append(row)
    return True


class Recorder:
    """Local to one worker. Keep only a small ring of de-identified table masks."""

    def __init__(self, root, pid):
        self.root = Path(root)
        self.pid = int(pid)
        self.recent = deque(maxlen=8)
        self.active = None
        self.path = None
        self.images = {}
        self.session = None
        self.buffer = deque(maxlen=8)
        self.after = None
        self.pending = None
        self.sampled = set()
        self.seq = 0
        self.deferred = None

    def observe(self, state, memory, epoch, started, image=None, context=None):
        if self.session != (started, epoch):
            self.finish("session_changed")
            self.session = (started, epoch)
        if state.get("phase") != "table":
            return
        drag = memory.own.pending
        self.recent.append(
            {
                "ts": round(time.time(), 3),
                "epoch": epoch,
                "state": summary(state),
                "expected_hand": sorted(memory.hand.expected)
                if memory.hand.expected is not None
                else None,
                "confirmed_hand": sorted(memory.hand.confirmed),
                "confirmed_table": sorted(memory.own.board.confirmed),
                "discarded": sorted(memory.out),
                "previous_drag": [drag.card, drag.target] if drag else None,
            }
        )
        self.seq += 1
        entry = dict(self.recent[-1], seq=self.seq, expected_hand=None, discarded=[])
        if context:
            entry.update(
                stalled=context.get("stalled", False),
                last_cover=context.get("last_cover"),
                memory_trump=context["trump"],
                expected_hand=sorted(context["expected"])
                if context["expected"] is not None
                else None,
                discarded=sorted(context["discarded"]),
                attacks=context["attacks"],
                confirmed_pairs=sorted(context["confirmed_pairs"]),
            )
        png = None
        stamp = time.monotonic()
        if image is not None and state.get("action") != "ready":
            try:
                png = table_snapshot.encode(image, state, diagnostics=entry)
                if png and len(png) > MAX_FRAME_BYTES:
                    entry["mask_error"] = "size"
                    png = None
            except Exception as exc:  # noqa: BLE001 - never fall back to source pixels
                entry["mask_error"] = type(exc).__name__
        frame = (stamp, entry, png)
        self.buffer.append(frame)
        if self.after is not None:
            path, report, images, left = self.after
            _append_frame(report, images, frame, "after")
            self.after = (path, report, images, left - 1) if left > 1 else None
            self._write(path, report, images)
        if self.pending:
            self._verify_success(memory, state, stamp)

    def acknowledged(self, phone, drag):
        """A transport acknowledgement only starts checking for a real move."""
        self.pending = None
        if (
            not drag
            or not drag.verified
            or drag.rejected
            or not drag.can_replan
            or drag.action in self.sampled
            or len(self.buffer) < 2
            or self.session is None
            or phone["started"] != self.session[0]
        ):
            return
        pair = list(self.buffer)[-2:]
        for _, entry, png in pair:
            state = entry["state"]
            if (
                not png
                or state.get("uncertain", True)
                or state["action"] != drag.action
                or tuple(state["hand"]) != drag.hand
                or tuple(map(tuple, state["piles"])) != drag.piles
            ):
                return
        self.pending = (drag, phone["display_number"], pair)

    def _verify_success(self, memory, state, stamp):
        drag, phone, pair = self.pending
        if stamp - pair[-1][0] > 15 or memory.own.pending is not drag:
            self.pending = None
        if (
            self.pending
            or stamp - pair[-1][0] > 15
            or drag.visible < 2
            or drag.card not in memory.own.confirmed
            or state.get("uncertain", True)
        ):
            return
        # A success is a card seen on the table in two clean observations,
        # never a guessed move, a game result or merely a successful HTTP call.
        outcome = list(self.buffer)[-2:]
        for _, entry, png in outcome:
            s = entry["state"]
            if (
                not png
                or s.get("uncertain", True)
                or s.get("own_card")
                or s.get("restored_table")
                or tuple(s.get("hand", ()))
                != tuple(c for c in drag.hand if c != drag.card)
                or not any(
                    (a == drag.target and b == drag.card)
                    if drag.target
                    else a == drag.card
                    for a, b in s.get("piles", ())
                )
            ):
                return
        report = {
            "version": 2,
            "kind": "success",
            "phone": phone,
            "game_started": self.session[0],
            "action": drag.action,
            "card": drag.card,
            "target": drag.target,
            "frames": [],
        }
        images = {}
        for f in pair:
            _append_frame(report, images, f, "confirmed")
        for f in outcome:
            _append_frame(report, images, f, "after")
        self.sampled.add(drag.action)
        self._write(self._slot(success=True), report, images)

    def _slot(self, *, success=False):
        root = self.root / "success" if success else self.root
        root.mkdir(parents=True, exist_ok=True)
        count = SUCCESS_SLOTS if success else SLOTS
        paths = [root / f"trefa-p{self.pid}-{n:02d}.zip" for n in range(1, count + 1)]
        return min(paths, key=lambda p: p.stat().st_mtime_ns if p.exists() else -1)

    def _save(self):
        # Replace only a fixed-size slot, atomically, on the same filesystem.
        if self.path is None:
            self.path = self._slot()
        self._write(self.path, self.active, self.images)

    @staticmethod
    def _write(path, report, images):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(
                        "report.json",
                        json.dumps(report, ensure_ascii=False, indent=2, default=int),
                    )
                    for name, data in images.items():
                        z.writestr(name, data, compress_type=zipfile.ZIP_STORED)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def _begin(self, phone, start, elapsed, reason, last_seq):
        self.after = None
        self.active = {
            "version": 2,
            "kind": "stall",
            "frames": [],
            "phone": phone["display_number"],
            "game_started": phone["started"],
            "blocked_since": round(time.time() - elapsed, 3),
            "reason": reason,
            "previous": list(self.recent),
            "samples": [],
            "outcome": "waiting",
        }
        self.start = start
        self.last_write = -10
        frames = [f for f in self.buffer if f[1]["seq"] <= last_seq]
        initial = [f for f in frames if f[0] <= start]
        for f in initial[:-1][-3:]:
            _append_frame(self.active, self.images, f, "before")
        if initial:
            _append_frame(self.active, self.images, initial[-1], "blocked")
        for f in [f for f in frames if f[0] > start][-2:]:
            _append_frame(self.active, self.images, f, "blocked")

    def blocked(self, phone, state, image, start, stamp, reason):
        elapsed = round(stamp - start, 3)
        if elapsed < CAPTURE_SECONDS:
            meta = {k: phone[k] for k in ("display_number", "started")}
            self.deferred = (meta, start, reason, self.seq)
            return
        self.deferred = None
        if self.active is None:
            self._begin(phone, start, elapsed, reason, self.seq)
        if elapsed - self.last_write < 8:
            return
        self.last_write = elapsed
        self.active.update(seconds=elapsed, last=summary(state), last_reason=reason)
        samples = self.active["samples"]
        if len(samples) < 2:
            if self.buffer:
                _append_frame(self.active, self.images, self.buffer[-1], "blocked")
            sample = {"seconds": elapsed, "state": summary(state)}
            try:
                readings, png = scans(image)
                sample["scans"] = readings
                if png:
                    name = f"cards-{len(samples) + 1}.png"
                    self.images[name] = png
                    sample["map"] = name
            except Exception as exc:  # noqa: BLE001 - preserve the event if image processing fails
                sample["scan_error"] = type(exc).__name__
            samples.append(sample)
        self._save()

    def finish(self, reason):
        boundary = reason in (
            "reset",
            "new_game",
            "session_changed",
            "monitor_stopped",
            "reconnect",
            "left_table",
            "ready",
            "await_deal",
        )
        # A good next capture may end the stall before a second blocked()
        # call. Keep the original blocked frames separate from the recovery.
        deferred, self.deferred = self.deferred, None
        if deferred and not boundary and self.active is None:
            phone, start, issue, seq = deferred
            elapsed = time.monotonic() - start
            if elapsed >= CAPTURE_SECONDS:
                self._begin(phone, start, elapsed, issue, seq)
        if boundary:
            self.after = self.pending = None
            self.sampled.clear()
            self.buffer.clear()
        if self.active is None:
            if boundary:
                self.recent.clear()
            return
        try:
            self.active.update(
                seconds=round(time.monotonic() - self.start, 3),
                outcome=reason,
                ended=round(time.time(), 3),
                final_frames=list(self.recent),
            )
            if self.buffer:
                for f in list(self.buffer)[-2:]:
                    _append_frame(
                        self.active,
                        self.images,
                        f,
                        "after" if reason == "move_confirmed" else "blocked",
                    )
            self._save()
            if not boundary:
                self.after = (self.path, self.active, self.images, 2)
        finally:
            if boundary:
                self.recent.clear()
            self.active = None
            self.images = {}
            self.path = None
