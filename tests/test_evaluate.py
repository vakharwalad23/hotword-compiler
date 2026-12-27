import numpy as np
import pytest
from evaluate import TEST_NAMES, TUNING_NAMES, Clip, count_names, longer_list, word_error_rate

SILENCE = np.zeros((1, 1), np.float32)


def test_names_count_only_when_spelled_exactly() -> None:
    clips = [Clip(SILENCE, "Ask Qwen."), Clip(SILENCE, "Ask Qwen."), Clip(SILENCE, "No name.")]
    assert count_names(["Qwen"], clips, ["Ask Qwen", "Ask Qwens", "Qwen"]) == ("1 of 2", "1 of 2")


@pytest.mark.parametrize(
    ("name", "spoken", "text", "strict"),
    [
        ("PostgreSQL", "Ask PostgreSQL now.", "Ask PostgreSQL now.", "1 of 1"),
        ("PostgreSQL", "Ask PostgreSQL now.", "Ask PostgreSQL SQL now.", "0 of 1"),
        ("PostgreSQL", "Ask PostgreSQL now.", "Ask PostgreSQL, sql now.", "0 of 1"),
        ("Qwen", "Ask Qwen now.", "Ask Qwen Qwen now.", "0 of 1"),
        # "is" is part of "Redis", but here it was spoken.
        ("Redis", "Redis is first.", "Redis is first.", "1 of 1"),
        ("Redis", "Redis is first.", "Redis dis is first.", "0 of 1"),
    ],
)
def test_strict_count_rejects_a_repeated_part(
    name: str, spoken: str, text: str, strict: str
) -> None:
    assert count_names([name], [Clip(SILENCE, spoken)], [text]) == (strict, "1 of 1")


def test_word_error_rate_ignores_case_and_punctuation() -> None:
    clips = [Clip(SILENCE, "IT'S A LONG DAY")]
    assert word_error_rate(clips, ["It's a long day."]) == 0
    assert word_error_rate(clips, ["It's a day."]) == pytest.approx(25)


def test_name_lists_do_not_overlap() -> None:
    assert not set(TUNING_NAMES) & set(longer_list(1000))
    assert len(set(longer_list(1000))) == 1000
    assert longer_list(20) == list(TEST_NAMES)
