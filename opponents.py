"""Conservative name matching for public tables only. Never identify a buyer by prefix."""
import re
import unicodedata


_LOOKALIKE = str.maketrans("асеорхуктмвні", "aceopxyktmbhi")
_END = re.compile(r"(?:\s*\.){2,}\s*$")


def cleaned(name):
    text = unicodedata.normalize("NFKC", name or "")
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return _END.sub("…", " ".join(text.split()))


def clipped(name):
    return cleaned(name).endswith("…")


def key(name):
    return "".join(cleaned(name).casefold().translate(_LOOKALIKE).split())


def matches(visible, target):
    shown, wanted = key(visible), key(target)
    a, b = shown.rstrip(".…"), wanted.rstrip(".…")
    if not a or not b:
        return False
    if a == b:
        return True
    if wanted.endswith("…") and a.startswith(b):
        return True
    # OCR sometimes drops the dots at the edge of an avatar. Only use
    # a substantial unmarked prefix; never search in the middle of a name.
    return b.startswith(a) and (shown.endswith((".", "…")) or len(a) >= 5)


def exclusion(connection, pid, name):
    """Read both lists together so a nick change also applies to the next Ready."""
    rows = connection.execute(
        """SELECT nick, 'own' FROM phones WHERE id<>? AND trim(nick)<>''
           UNION ALL SELECT nick, 'blocked' FROM blocks""", (pid,)
    )
    for target, reason in rows:
        if not re.search(r"\w", key(name)):
            return "unknown"
        if matches(name, target):
            return reason
    return ""
