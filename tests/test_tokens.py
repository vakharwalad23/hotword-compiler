from pathlib import Path

import pytest

from hotword_compiler.tokens import HotwordError, load_tokenizer, words_to_pieces


def test_words_become_pieces(tiny_dir: Path) -> None:
    tokenizer = load_tokenizer(tiny_dir / "tokenizer.json")
    assert words_to_pieces(tokenizer, [" abc ", "", "ab", "abc"]) == {
        "abc": [1, 2, 3],
        "ab": [1, 2],
    }


@pytest.mark.parametrize("words", [[], ["", "  "], ["a7"], ["<unk>"]])
def test_unusable_words_are_rejected(tiny_dir: Path, words: list[str]) -> None:
    with pytest.raises(HotwordError):
        words_to_pieces(load_tokenizer(tiny_dir / "tokenizer.json"), words)
