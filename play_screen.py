"""Local OCR for onboarding. Only the two supported actions return coordinates."""

import re
from typing import NamedTuple

import live_turns

_UNSUPPORTED = re.compile(
    r"security requirements|not compatible|isn['’]t compatible|incompatible with|"
    r"does not support this device|требовани\w* безопасности|несовместим|"
    r"не совместим|не поддерживается на|не поддерживает это приложение"
)
_MANUAL = re.compile(
    r"@|password|passkey|captcha|verification|verify|choose an account|select an account|"
    r"another account|google account|email or phone|confirm|allow|agree|accept|"
    r"terms of service|privacy policy|consent|payment|purchase confirmation|sign up|"
    r"authentication (?:required|cancelled|canceled)|отмена авторизации|"
    r"\b(buy|subscribe|pay|code|pin)\b|[₽$€£]|"
    r"парол|ключ доступа|капч|подтверд|проверочн|выберите аккаунт|аккаунт\w* google|"
    r"другой аккаунт|электронн\w* почт|номер телефона|разрешить|соглас|принимаю|принять|"
    r"условия использован|конфиденциальност|оплат|купить|подписаться|\bкод\b"
)
_TITLE = r"durak online|дурак онлайн"
_GOOGLE = (
    r"(?:(?:sign in|log in) with |войти (?:через|с помощью) )"
    r"google(?: play(?: games| игры| игр)?)?"
)


class _Line(NamedTuple):
    text: str
    left: float
    x: float
    y: float


def _lines(words, width, height):
    # Windows OCR returns word boxes without line IDs. Match whole rows so a
    # sentence containing an action verb cannot be confused with a button.
    rows = []
    for word in sorted(words, key=lambda w: w["y"] + w["h"] / 2):
        middle = word["y"] + word["h"] / 2
        if not rows or middle - rows[-1][0] > word["h"] * 0.55:
            rows.append((middle, []))
        rows[-1][1].append(word)
    for _, row in rows:
        row.sort(key=lambda w: w["x"])
        text = " ".join(" ".join(w["s"] for w in row).casefold().split())
        left = row[0]["x"]
        right = row[-1]["x"] + row[-1]["w"]
        y = sum(w["y"] + w["h"] / 2 for w in row) / len(row)
        yield _Line(text, left / width, (left + right) / (2 * width), y / height)


def _unique(lines, pattern):
    # The same control can be read by both language engines.
    hits = [line for line in lines if re.fullmatch(pattern, line.text)]
    if hits and all(
        abs(other.x - hits[0].x) < 0.035 and abs(other.y - hits[0].y) < 0.01
        for other in hits
    ):
        return hits[0]
    return None


def _sheet_header(lines):
    """The Play Store can show the app in a sheet over its dimmed home screen."""
    title = _unique(lines, _TITLE)
    if not title or not (0.34 < title.y < 0.72 and 0.16 < title.left < 0.45):
        return None
    header = _unique(
        [
            line
            for line in lines
            if line.left < 0.18 and 0.035 < title.y - line.y < 0.16
        ],
        r"google\s+p[l1i]ay(?:\s*[⋮:•.·|]+)?(?:\s*[xх×✕])?",
    )
    return header


def _store(lines, text, sheet=None):
    if re.search(r"sign in|log in|войти|вход в аккаунт|авторизоваться", text):
        return "manual", None
    title = _unique(lines, _TITLE)
    publisher = _unique(lines, "magic board")
    if not (
        title
        and publisher
        and (sheet or 0.04 < title.y < 0.31)
        and 0 < publisher.y - title.y < 0.075
        and abs(title.left - publisher.left) < 0.09
    ):
        return "unknown", None
    if any(
        publisher.y < line.y < publisher.y + 0.27
        and re.fullmatch(
            r"(?:pending|downloading|installing|ожидание скачивания|скачивание|установка)[.…]*",
            line.text,
        )
        for line in lines
    ):
        return "downloading", None
    button = _unique(lines, "install|установить")
    if (
        button
        and 0.30 < button.x < 0.70
        and 0.025 < button.y - publisher.y < 0.27
        and button.y < (0.94 if sheet else 0.50)
        and (not sheet or (0.38 < button.x < 0.62 and button.y - publisher.y > 0.08))
        and not any(
            re.search(
                r"\b(?:sponsored|ad|advertisement|реклама|рекламное объявление)\b",
                line.text,
            )
            and "есть реклама" not in line.text
            for line in lines
            if line.y < button.y and (not sheet or line.y >= sheet.y - 0.02)
        )
    ):
        return "install", button
    return "unknown", None


def _game(lines):
    header = _unique(lines, _TITLE + r"|durak|дурак")
    auth = _unique(
        lines, r"авторизация|выберите способ входа|sign in|log in|choose sign-in method"
    )
    button = _unique(lines, _GOOGLE + r"|google play (?:games|игры)")
    if (
        button
        and 0.24 < button.x < 0.76
        and 0.27 < button.y < 0.91
        and header
        and header.y < button.y
        and ((auth and auth.y < button.y) or re.fullmatch(_GOOGLE, button.text))
    ):
        return "google", button
    if auth or button:
        return "manual", None
    return "unknown", None


def recognize(image, stage):
    """Return a short label and optional pixel coordinates, never OCR text."""
    if stage not in ("store", "game"):
        raise ValueError("Неизвестный этап настройки")
    width, height = image.size
    lines = [
        line
        for lang in ("ru", "en")
        for line in _lines(live_turns.ocr(image, lang), width, height)
    ]
    sheet = _sheet_header(lines) if stage == "store" else None
    # OCR reads the dimmed category icon as a standalone @. Ignore only
    # that token above a verified sheet. Emails and prompts still veto taps.
    text = " ".join(
        re.sub(r"(?<!\S)@(?!\S)", "", line.text)
        if sheet and line.y < sheet.y - 0.06
        else line.text
        for line in lines
    )
    if _UNSUPPORTED.search(text):
        return "unsupported", None
    if _MANUAL.search(text):
        return "manual", None
    label, button = _store(lines, text, sheet) if stage == "store" else _game(lines)
    if button is None:
        return label, None
    return label, (round(button.x * width), round(button.y * height))
