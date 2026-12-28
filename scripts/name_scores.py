"""Score names and other words on real speech."""

import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from typing import NamedTuple

import jiwer
import numpy as np
from numpy.typing import NDArray

NOT_WORDS = {"uh", "um", "inaudible", "unk"}
RESAMPLES = 2000
SEED = 0

Name = tuple[str, ...]


class Tally(NamedTuple):
    """Counts of one clip, or sums over clips."""

    spoken: int
    found: int
    false: int
    words: int
    errors: int
    other_words: int
    other_errors: int


# Numerator and denominator of each rate, as fields of a Tally.
RATES = {
    "names found": ("found", "spoken"),
    "WER, all words": ("errors", "words"),
    "WER, other words": ("other_errors", "other_words"),
}


def normalize(text: str) -> Name:
    """Split a text into lower-case words of a-z and 0-9, without fillers and marks."""
    words = re.sub(r"[^a-z0-9]", " ", text.lower()).split()
    return tuple(word for word in words if word not in NOT_WORDS)


def find_names(words: Sequence[str], names: Iterable[str]) -> list[range]:
    """Walk through the words and return the positions of each name, longest name first."""
    known = {normalize(name) for name in names} - {()}
    sizes = sorted({len(name) for name in known}, reverse=True)
    found = []
    start = 0
    while start < len(words):
        candidates = (tuple(words[start : start + size]) for size in sizes)
        length = next((len(name) for name in candidates if name in known), 0)
        if length:
            found.append(range(start, start + length))
        start += length or 1
    return found


def count_names(words: Sequence[str], names: Iterable[str]) -> Counter[Name]:
    """Count how often each name is written."""
    return Counter(tuple(words[i] for i in place) for place in find_names(words, names))


def score(spoken: str, text: str, names: Collection[str]) -> Tally:
    """Compare the text of one clip with the spoken text."""
    reference, written = normalize(spoken), normalize(text)
    expected, actual = count_names(reference, names), count_names(written, names)
    inside = {i for place in find_names(reference, names) for i in place}
    inserted, wrong = _errors(reference, written)
    return Tally(
        spoken=expected.total(),
        found=(expected & actual).total(),
        false=(actual - expected).total(),
        words=len(reference),
        errors=inserted + len(wrong),
        other_words=len(reference) - len(inside),
        other_errors=inserted + len(wrong - inside),
    )


def _errors(reference: Name, written: Name) -> tuple[int, set[int]]:
    """Return the number of inserted words and the positions of wrong or missing words."""
    if not reference:
        return len(written), set()
    aligned = jiwer.process_words(" ".join(reference), " ".join(written))
    wrong = {
        i
        for chunk in aligned.alignments[0]
        if chunk.type in ("substitute", "delete")
        for i in range(chunk.ref_start_idx, chunk.ref_end_idx)
    }
    return aligned.insertions, wrong


def total(tallies: Iterable[Tally]) -> Tally:
    """Add up the counts of several clips."""
    return Tally(*map(sum, zip(*tallies, strict=True)))


def rate(tally: Tally, name: str) -> float:
    """Return one of the rates in percent."""
    part, whole = RATES[name]
    return 100 * float(getattr(tally, part)) / float(getattr(tally, whole))


def interval(
    before: Sequence[Tally], after: Sequence[Tally], calls: Sequence[str], name: str
) -> tuple[float, float]:
    """Return the 95% interval of the change in a rate, resampling whole calls."""
    draws = np.random.default_rng(SEED).integers(len(set(calls)), size=(RESAMPLES, len(set(calls))))
    old, new = (
        _resampled_rate(_by_call(tallies, calls), draws, name) for tallies in (before, after)
    )
    low, high = np.percentile(new - old, [2.5, 97.5])
    return float(low), float(high)


def _by_call(tallies: Sequence[Tally], calls: Sequence[str]) -> NDArray[np.int64]:
    """Add up the clips of each call, as an array [calls, fields]."""
    rows = [
        total(tally for tally, owner in zip(tallies, calls, strict=True) if owner == call)
        for call in sorted(set(calls))
    ]
    return np.array(rows, np.int64)


def _resampled_rate(
    by_call: NDArray[np.int64], draws: NDArray[np.int64], name: str
) -> NDArray[np.float64]:
    """Return the rate in percent for every draw of calls."""
    part, whole = (by_call[draws, Tally._fields.index(field)].sum(axis=1) for field in RATES[name])
    rates: NDArray[np.float64] = 100 * part / whole
    return rates
