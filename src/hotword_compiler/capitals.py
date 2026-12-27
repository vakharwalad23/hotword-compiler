"""Restore the capitals of names in finished text."""

import re
from collections.abc import Iterable, Mapping


def capitals_map(names: Iterable[str]) -> tuple[dict[str, str], list[list[str]]]:
    """Map lower case to the right spelling, and list the names that differ only in capitals."""
    spellings: dict[str, list[str]] = {}
    for name in names:
        spellings.setdefault(name.lower(), []).append(name)
    capitals = {key: found[0] for key, found in spellings.items() if len(found) == 1}
    return capitals, [found for found in spellings.values() if len(found) > 1]


def fix_capitals(text: str, capitals: Mapping[str, str]) -> str:
    """Give every whole word that is a key its right spelling."""
    if not capitals:
        return text
    # Longest first, so that a name wins over a shorter name it starts with.
    keys = "|".join(re.escape(key) for key in sorted(capitals, key=len, reverse=True))
    return re.sub(
        rf"(?<!\w)(?:{keys})(?!\w)",
        lambda match: capitals.get(match[0].lower(), match[0]),
        text,
        flags=re.IGNORECASE,
    )
