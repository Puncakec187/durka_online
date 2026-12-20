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

import table_view as tv

SLOTS = 20
FIELDS = (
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
    "corrected_attack_suit",
    "rechecked_done",
    "verified_fan",
    "restored_table",
    "restored_card",
    "own_card",
    "isolated_defence",
    "edge_defence",
    "rejected_card",
    "replan",
    "check_trump",
    "pass_only",
    "done_only",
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


class Recorder:
    """One recorder per phone. Write on long stalls, never on normal moves."""

    def __init__(self, root, pid):
        self.root = Path(root)
        self.pid = int(pid)
        self.recent = deque(maxlen=8)
        self.active = None
        self.path = None
        self.images = {}
        self.session = None

    def observe(self, state, memory, epoch, started):
        if self.session != (started, epoch):
            self.finish("session_changed")
            self.recent.clear()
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

    def _slot(self):
        self.root.mkdir(parents=True, exist_ok=True)
        paths = [
            self.root / f"trefa-p{self.pid}-{n:02d}.zip" for n in range(1, SLOTS + 1)
        ]
        return min(paths, key=lambda p: p.stat().st_mtime_ns if p.exists() else -1)

    def _save(self):
        # Replace only a fixed-size slot, atomically, on the same filesystem.
        if self.path is None:
            self.path = self._slot()
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as out:
                tmp = Path(out.name)
                with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(
                        "report.json",
                        json.dumps(
                            self.active, ensure_ascii=False, indent=2, default=int
                        ),
                    )
                    for name, data in self.images.items():
                        z.writestr(name, data)
            os.replace(tmp, self.path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def blocked(self, phone, state, image, start, stamp, reason):
        elapsed = round(stamp - start, 3)
        if self.active is None:
            self.active = {
                "version": 1,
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
        if elapsed - self.last_write < 8:
            return
        self.last_write = elapsed
        self.active.update(seconds=elapsed, last=summary(state), last_reason=reason)
        samples = self.active["samples"]
        if len(samples) < 2:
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
        if self.active is None:
            return
        try:
            self.active.update(
                seconds=round(time.monotonic() - self.start, 3),
                outcome=reason,
                ended=round(time.time(), 3),
                final_frames=list(self.recent),
            )
            self._save()
        finally:
            self.active = None
            self.images.clear()
            self.path = None
