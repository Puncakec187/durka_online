"""Replay local table masks. No credentials, phone controllers or input events."""

import argparse
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import live_turns
import table_snapshot
import table_view

ROOT = Path(__file__).resolve().parent / "data" / "diagnostics"
ARCHIVE = re.compile(r"trefa-p[0-9]{1,12}-[0-9]{2}\.zip")
IMAGE = re.compile(r"frame-(?:0[1-9]|1[0-2])\.png")
FIELDS = {
    "action": "ход",
    "hand": "рука",
    "piles": "стол",
    "trump": "козырь",
    "stock_empty": "колода",
}


@dataclass
class Result:
    frames: int = 0
    matched: int = 0
    hands: int = 0
    boards: int = 0
    changed: list[str] = field(default_factory=list)
    resolved: int = 0
    unresolved: int = 0
    skipped: int = 0
    legacy: int = 0
    errors: list[str] = field(default_factory=list)


def _read(archive, name, limit):
    part = archive.getinfo(name)
    if part.file_size > limit or part.compress_type not in (
        zipfile.ZIP_DEFLATED,
        zipfile.ZIP_STORED,
    ):
        raise ValueError("Unexpected archive member")
    with archive.open(part) as stream:
        return stream.read(limit + 1)


def _recognize(data, frame):
    # Never use the expected result to fill in missing pixels. Only reuse the
    # evidence which was available before recognition on this particular phone.
    with table_snapshot.decode(data) as image:
        if frame.get("state", {}).get("reader") == "neural":
            state = table_view.read_live_table(image)
        else:
            state = table_view.read_table(image)
        if not state or state.get("phase") != "table":
            return {}
        if not state.get("uncertain"):
            return state
        expected = frame.get("expected_hand")
        return table_view.recover_frame(
            image,
            state,
            stalled=frame.get("stalled") is True,
            last_cover=frame.get("last_cover"),
            trump=frame.get("memory_trump"),
            expected=set(expected) if expected is not None else None,
            discarded=set(frame.get("discarded") or ()),
            attacks=frame.get("attacks"),
            confirmed_pairs={tuple(p) for p in frame.get("confirmed_pairs") or ()},
        )


def _compare(result, label, frame, state):
    expected = frame["state"]
    result.frames += 1
    changes = [v for k, v in FIELDS.items() if expected.get(k) != state.get(k)]
    if expected.get("uncertain") is False:
        # Old masks may omit the trump indicator. Count exact card matches
        # separately without relaxing the comparison of the whole frame.
        result.hands += "hand" in expected and expected["hand"] == state.get("hand")
        result.boards += "piles" in expected and expected["piles"] == state.get("piles")
        if state.get("uncertain", True):
            changes.append("неполное распознавание")
        if changes:
            result.changed.append(f"{label} · {', '.join(changes)}")
        else:
            result.matched += 1
    if frame.get("stage") == "blocked":
        # A candidate is not proof of recovery. No dispatch or second-frame
        # confirmation takes place in this single-image comparison. Reject
        # apparent improvements caused by losing hand cards or entire piles.
        if (
            state.get("action") == expected.get("action")
            and len(state.get("hand", ())) >= len(expected.get("hand", ()))
            and len(state.get("piles", ())) >= len(expected.get("piles", ()))
            and (expected.get("uncertain") or not changes)
            and live_turns.turn(state)
        ):
            result.resolved += 1
        else:
            result.unresolved += 1


def _archive(path, result):
    source = f"success/{path.name}" if path.parent.name == "success" else path.name
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("Archive too large")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) > 32 or len(names) != len(set(names)):
            raise ValueError("Unexpected file list")
        report = json.loads(_read(archive, "report.json", 1024 * 1024))
        if report.get("version") == 1:
            result.legacy += 1
            return
        if report.get("version") != 2 or report.get("kind") not in ("stall", "success"):
            raise ValueError("Unknown format")
        frames = report.get("frames", [])
        if not isinstance(frames, list) or len(frames) > 12:
            raise ValueError("Unexpected frame list")
        for index, frame in enumerate(frames, 1):
            label = f"{source} · №{index}"
            try:
                name = frame.get("image")
                if not name:
                    result.skipped += 1
                    continue
                if not IMAGE.fullmatch(name):
                    raise ValueError("Unknown frame name")
                data = _read(archive, name, table_snapshot.MAX_BYTES)
                _compare(result, label, frame, _recognize(data, frame))
            except Exception:  # noqa: BLE001 - malformed frame must not stop other cases
                result.errors.append(label)


def replay(root=ROOT):
    result = Result()
    root = Path(root)
    for folder in (root, root / "success"):
        if not folder.is_dir() or folder.is_symlink():
            continue
        for path in sorted(folder.glob("trefa-p*.zip")):
            if not ARCHIVE.fullmatch(path.name) or path.is_symlink():
                continue
            try:
                _archive(path, result)
            except Exception:  # noqa: BLE001 - do not echo private archive contents
                result.errors.append(path.name)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Сверка локальных масок игрового стола"
    )
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT)
    result = replay(parser.parse_args(argv).folder)
    print(
        f"Проверено кадров {result.frames} · без маски {result.skipped} · старых архивов {result.legacy}"
    )
    if result.frames:
        clear = result.matched + len(result.changed)
        if clear:
            print(
                f"Совпадения с журналом · рука {result.hands}/{clear} · стол {result.boards}/{clear}"
            )
        print(
            f"Чёткие кадры · совпало {result.matched} · требуют сверки {len(result.changed)}"
        )
        print(
            f"Кадры зависаний · найден вариант хода {result.resolved} · без решения {result.unresolved}"
        )
        print("Проверка по маскам не подтверждает выполнение хода на телефоне.")
    if result.changed:
        print("Маска может изменить распознавание. Проверьте расхождения вручную.")
        for line in result.changed:
            print(line)
    for label in result.errors:
        print(f"Ошибка проверки · {label}")
    return int(bool(result.errors))


if __name__ == "__main__":
    raise SystemExit(main())
