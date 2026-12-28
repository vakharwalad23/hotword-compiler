"""Load the tokenizer and turn hotwords into token pieces."""

import string
from collections.abc import Iterable, Mapping
from pathlib import Path

from tokenizers import CompiledTokenizer, Tokenizer

# Swaps digits for a letter, which the tokenizer does not cut out of the text.
NO_DIGITS = str.maketrans(dict.fromkeys(string.digits, "x"))


class HotwordError(ValueError):
    """A hotword list that cannot be compiled."""


def load_tokenizer(path: Path) -> CompiledTokenizer:
    """Load a tokenizer.json file."""
    return Tokenizer.from_file(str(path)).compile()


def _pieces(tokenizer: CompiledTokenizer, word: str) -> list[int]:
    """Split a word into pieces, or return nothing if the model cannot spell it."""
    ids = list(tokenizer.encode(word).ids)
    # Parakeet lists its digits as added tokens, next to the unknown and control tokens.
    refused = {i for i, token in tokenizer.added_tokens.items() if not token.content.isdecimal()}
    return [] if refused.intersection(ids) else ids


def _keeps_spacing(tokenizer: CompiledTokenizer, word: str, text: str) -> bool:
    """Check that the digits of a word did not move its spaces in the decoded text."""
    expected = tokenizer.decode(tokenizer.encode(word.translate(NO_DIGITS)).ids)
    return text.translate(NO_DIGITS) == expected.translate(NO_DIGITS)


def words_to_pieces(tokenizer: CompiledTokenizer, words: Iterable[str]) -> dict[str, list[int]]:
    """Map each distinct word to its pieces, rejecting words the model cannot spell."""
    pieces: dict[str, list[int]] = {}
    for word in filter(None, (word.strip() for word in words)):
        ids = _pieces(tokenizer, word)
        if not ids:
            raise HotwordError(f"the tokenizer has no pieces for {word!r}")
        # The tokenizer cleans up spaces and accents, so key by the text the model would write.
        text = tokenizer.decode(ids)
        if not _keeps_spacing(tokenizer, word, text):
            raise HotwordError(
                f"the tokenizer changes the spacing of {word!r} to {text!r}, "
                "because it splits names at digits"
            )
        pieces[text] = ids
    if not pieces:
        raise HotwordError("give at least one hotword")
    return pieces


def lower_case_variants(
    tokenizer: CompiledTokenizer, names: Mapping[str, list[int]]
) -> dict[str, list[int]]:
    """Map each name with a small first letter to its pieces, unless it is already a name."""
    small = (name[0].lower() + name[1:] for name in names)
    variants = {word: _pieces(tokenizer, word) for word in small if word not in names}
    return {word: pieces for word, pieces in variants.items() if pieces}
