"""Load the tokenizer and turn hotwords into token pieces."""

from collections.abc import Iterable
from pathlib import Path

from tokenizers import CompiledTokenizer, Tokenizer


class HotwordError(ValueError):
    """A hotword list that cannot be compiled."""


def load_tokenizer(path: Path) -> CompiledTokenizer:
    """Load a tokenizer.json file."""
    return Tokenizer.from_file(str(path)).compile()


def words_to_pieces(tokenizer: CompiledTokenizer, words: Iterable[str]) -> dict[str, list[int]]:
    """Map each distinct word to its pieces, rejecting words the model cannot spell."""
    special = set(tokenizer.added_tokens)
    pieces: dict[str, list[int]] = {}
    for word in filter(None, (word.strip() for word in words)):
        ids = list(tokenizer.encode(word).ids)
        if not ids or special.intersection(ids):
            raise HotwordError(f"the tokenizer has no pieces for {word!r}")
        pieces[word] = ids
    if not pieces:
        raise HotwordError("give at least one hotword")
    return pieces
