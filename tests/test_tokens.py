import string
from pathlib import Path

import pytest
from tokenizers import (
    AddedToken,
    CompiledTokenizer,
    Tokenizer,
    decoders,
    models,
    normalizers,
    piece_normalizers,
)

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


@pytest.fixture
def digit_tokenizer() -> CompiledTokenizer:
    """Build a tokenizer that keeps digits and control tokens in one list, as Parakeet does."""
    pieces = ["<unk>", "<|spk1|>", *string.digits, "\u2581", *string.ascii_letters]
    vocab = {piece: i for i, piece in enumerate(pieces)}
    tokenizer = Tokenizer(models.BPE(vocab, [], unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Replace("\ufeff", ""), normalizers.Strip(strip_left=False, strip_right=True)]
    )
    tokenizer.piece_normalizer = piece_normalizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    tokenizer.add_special_tokens(["<unk>"])
    tokenizer.add_tokens(
        [AddedToken(piece, normalized=False) for piece in ["<|spk1|>", *string.digits]]
    )
    return tokenizer.compile()


@pytest.mark.parametrize("word", ["DDR5", "Tele2 Russia", "GP500", "2021"])
def test_names_with_digits_are_accepted(digit_tokenizer: CompiledTokenizer, word: str) -> None:
    names = words_to_pieces(digit_tokenizer, [word])
    assert list(names) == [word]
    assert digit_tokenizer.decode(names[word]) == word


def test_cleaned_up_name_with_a_digit_is_accepted(digit_tokenizer: CompiledTokenizer) -> None:
    assert list(words_to_pieces(digit_tokenizer, ["\ufeffDDR5"])) == ["DDR5"]


@pytest.mark.parametrize("word", ["Ab\u4e2d", "DDR5\u4e2d", "Ab<unk>", "Ab<|spk1|>"])
def test_unknown_and_control_tokens_are_refused(
    digit_tokenizer: CompiledTokenizer, word: str
) -> None:
    with pytest.raises(HotwordError, match="no pieces"):
        words_to_pieces(digit_tokenizer, [word])


@pytest.mark.parametrize(
    ("word", "written"),
    [("5G smartphone", "5 G smartphone"), ("Witcher 3", "Witcher3"), ("A 3b 1", "A3 b1")],
    ids=["letter-after-digit", "space-before-digit", "same-number-of-spaces"],
)
def test_name_that_would_lose_its_spacing_is_refused(
    digit_tokenizer: CompiledTokenizer, word: str, written: str
) -> None:
    with pytest.raises(HotwordError, match=f"spacing.*'{word}'.*'{written}'"):
        words_to_pieces(digit_tokenizer, [word])
