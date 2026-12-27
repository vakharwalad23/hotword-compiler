from pathlib import Path

import pytest
from tokenizers import Tokenizer, models

from hotword_compiler.tokens import (
    HotwordError,
    load_tokenizer,
    lower_case_variants,
    words_to_pieces,
)


def test_words_become_pieces(tiny_dir: Path) -> None:
    tokenizer = load_tokenizer(tiny_dir / "tokenizer.json")
    assert words_to_pieces(tokenizer, [" abc ", "", "ab", "abc"]) == {
        "abc": [1, 2, 3],
        "ab": [1, 2],
    }


def test_names_are_spelled_the_way_the_model_writes_them(tiny_dir: Path) -> None:
    tokenizer = load_tokenizer(tiny_dir / "tokenizer.json")
    names = words_to_pieces(tokenizer, ["\ufeffAbc"])
    assert list(names) == ["Abc"]
    assert list(lower_case_variants(tokenizer, names)) == ["abc"]


@pytest.mark.parametrize("words", [[], ["", "  "], ["a7"], ["<unk>"]])
def test_unusable_words_are_rejected(tiny_dir: Path, words: list[str]) -> None:
    with pytest.raises(HotwordError):
        words_to_pieces(load_tokenizer(tiny_dir / "tokenizer.json"), words)


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        (["Abc"], {"abc": [1, 2, 3]}),
        (["ABc"], {"aBc": [1, 2, 24, 3]}),
        (["abc"], {}),
        (["Abc", "abc"], {}),
        (["Abc", "Bc"], {"abc": [1, 2, 3], "bc": [2, 3]}),
    ],
    ids=["different-pieces", "inner-capital", "already-lower-case", "another-name", "two-names"],
)
def test_lower_case_variants(
    tiny_dir: Path, words: list[str], expected: dict[str, list[int]]
) -> None:
    tokenizer = load_tokenizer(tiny_dir / "tokenizer.json")
    names = words_to_pieces(tokenizer, words)
    assert lower_case_variants(tokenizer, names) == expected
    assert not any(names[word] in expected.values() for word in words)


def test_variant_without_pieces_is_skipped(tmp_path: Path) -> None:
    tokenizer = Tokenizer(models.WordLevel({"<unk>": 0, "Abc": 1}, unk_token="<unk>"))
    tokenizer.add_special_tokens(["<unk>"])
    assert lower_case_variants(tokenizer.compile(), {"Abc": [1]}) == {}
