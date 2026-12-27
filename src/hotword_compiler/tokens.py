"""Load the tokenizer and turn hotwords into token pieces."""

from collections.abc import Iterable, Mapping
from pathlib import Path

from tokenizers import CompiledTokenizer, Tokenizer


class HotwordError(ValueError):
    """A hotword list that cannot be compiled."""


def load_tokenizer(path: Path) -> CompiledTokenizer:
    """Load a tokenizer.json file."""
    return Tokenizer.from_file(str(path)).compile()


def _pieces(tokenizer: CompiledTokenizer, word: str) -> list[int]:
    """Split a word into pieces, or return nothing if the model cannot spell it."""
    ids = list(tokenizer.encode(word).ids)
    return [] if set(tokenizer.added_tokens).intersection(ids) else ids


def words_to_pieces(tokenizer: CompiledTokenizer, words: Iterable[str]) -> dict[str, list[int]]:
    """Map each distinct word to its pieces, rejecting words the model cannot spell."""
    pieces: dict[str, list[int]] = {}
    for word in filter(None, (word.strip() for word in words)):
        ids = _pieces(tokenizer, word)
        if not ids:
            raise HotwordError(f"the tokenizer has no pieces for {word!r}")
        # The tokenizer cleans up spaces and accents, so key by the text the model would write.
        pieces[tokenizer.decode(ids)] = ids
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
