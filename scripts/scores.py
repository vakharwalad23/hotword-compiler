"""Score the text that a system wrote against the text that was spoken."""

import re
from collections.abc import Sequence
from typing import NamedTuple

import jiwer
from tokenizers import CompiledTokenizer

from hotword_compiler.decode import Transcript


class Counts(NamedTuple):
    """Spoken names, and how many of them are correct, have exact capitals or are repeated."""

    spoken: int
    strict: int
    exact: int
    repeats: int


def count_names(names: Sequence[str], spoken: Sequence[str], texts: Sequence[str]) -> Counts:
    """Count the names that are spelled without a repeated part, capitals ignored and exact."""
    rows = [
        (name, said, text)
        for said, text in zip(spoken, texts, strict=True)
        for name in names
        if has_word(name, said)
    ]
    repeated = [repeats_part(*row) for row in rows]
    clean = [(name, text) for (name, _, text), bad in zip(rows, repeated, strict=True) if not bad]
    return Counts(
        spoken=len(rows),
        strict=sum(has_word(name.lower(), text.lower()) for name, text in clean),
        exact=sum(has_word(name, text) for name, text in clean),
        repeats=sum(repeated),
    )


def has_word(word: str, text: str) -> bool:
    """Tell whether a text contains a word on its own."""
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def repeats_part(name: str, spoken: str, text: str) -> bool:
    """Tell whether the name is followed by a part of itself that was not spoken there."""
    following = rf"(?<!\w){re.escape(name.lower())}\W*(\w+)"
    expected = re.findall(following, spoken.lower())
    found = re.findall(following, text.lower())
    return any(word in name.lower() and word not in expected for word in found)


def last_piece_frame(name: str, transcript: Transcript, tokenizer: CompiledTokenizer) -> int | None:
    """Return the frame on which the last piece of a name was written, if it is spelled."""
    tokens = transcript.tokens
    text = tokenizer.decode(tokens).lower()
    match = re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", text)
    if match is None:
        return None
    lengths = [len(tokenizer.decode(tokens[: n + 1])) for n in range(len(tokens))]
    return next(
        frame
        for frame, length in zip(transcript.frames, lengths, strict=True)
        if length >= match.end()
    )


def word_error_rate(spoken: Sequence[str], texts: Sequence[str]) -> float:
    """Return WER in percent, ignoring case and punctuation."""
    return 100 * _compare(spoken, texts).wer


def deletions(spoken: Sequence[str], texts: Sequence[str]) -> int:
    """Count the spoken words that are missing from the texts."""
    return _compare(spoken, texts).deletions


def _compare(spoken: Sequence[str], texts: Sequence[str]) -> jiwer.WordOutput:
    """Align the words of the texts."""
    return jiwer.process_words([_plain(s) for s in spoken], [_plain(t) for t in texts])


def _plain(text: str) -> str:
    """Keep lower-case words and apostrophes."""
    return " ".join(re.sub(r"[^\w' ]", " ", text.lower()).split())
