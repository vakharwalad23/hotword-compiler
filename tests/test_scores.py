import pytest
from scores import Counts, count_names, deletions, last_piece_frame, word_error_rate
from tokenizers import CompiledTokenizer, Tokenizer, decoders, models

from hotword_compiler.decode import Transcript


@pytest.fixture
def pieces() -> CompiledTokenizer:
    vocab = {piece: i for i, piece in enumerate(["_Ask", "_No", "_no", "S", "QL", "_now"])}
    tokenizer = Tokenizer(models.BPE(vocab, []))
    tokenizer.decoder = decoders.Metaspace("_")
    return tokenizer.compile()


@pytest.mark.parametrize(
    ("name", "spoken", "text", "expected"),
    [
        ("NoSQL", "Ask NoSQL now.", "Ask NoSQL now.", Counts(1, 1, 1, 0)),
        ("NoSQL", "Ask NoSQL now.", "Ask noSQL now.", Counts(1, 1, 0, 0)),
        ("NoSQL", "Ask NoSQL now.", "Ask no SQL now.", Counts(1, 0, 0, 0)),
        ("NoSQL", "Ask NoSQL now.", "Ask noSQL, sql now.", Counts(1, 0, 0, 1)),
        ("NoSQL", "Ask NoSQL now.", "Ask NoSQLQL now.", Counts(1, 0, 0, 1)),
        ("Qwen", "Ask Qwen now.", "Ask Qwens now.", Counts(1, 0, 0, 0)),
        ("Qwen", "Ask Qwen now.", "Ask Qwen Qwen now.", Counts(1, 0, 0, 1)),
        # "is" is part of "Redis", but here it was spoken.
        ("Redis", "Redis is first.", "Redis is first.", Counts(1, 1, 1, 0)),
        ("Redis", "Redis is first.", "Redis dis is first.", Counts(1, 0, 0, 1)),
        ("Redis", "No name.", "Redis.", Counts(0, 0, 0, 0)),
    ],
)
def test_count_names(name: str, spoken: str, text: str, expected: Counts) -> None:
    assert count_names([name], [spoken], [text]) == expected


@pytest.mark.parametrize(
    ("tokens", "frame"),
    [([0, 1, 3, 4, 5], 7), ([0, 2, 3, 4], 7), ([0, 1, 5], None), ([1, 3, 4, 3, 4], None)],
    ids=["name", "other-capitals", "not-spelled", "glued-repeat"],
)
def test_last_piece_frame(pieces: CompiledTokenizer, tokens: list[int], frame: int | None) -> None:
    transcript = Transcript(tokens, [2, 4, 5, 7, 9][: len(tokens)], steps=0)
    assert last_piece_frame("NoSQL", transcript, pieces) == frame


def test_word_errors_ignore_case_and_punctuation() -> None:
    spoken = ["IT'S A LONG DAY"]
    assert word_error_rate(spoken, ["It's a long day."]) == 0
    assert word_error_rate(spoken, ["It's a day."]) == pytest.approx(25)
    assert deletions(spoken, ["It's a day."]) == 1
    assert deletions(spoken, ["It's a very long day."]) == 0
