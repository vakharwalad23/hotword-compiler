import numpy as np
import pytest
from evaluate import TEST_NAMES, TUNING_NAMES, Clip, count_names, longer_list, word_error_rate

SILENCE = np.zeros((1, 1), np.float32)


def test_names_count_only_when_spelled_exactly() -> None:
    clips = [Clip(SILENCE, "Ask Qwen."), Clip(SILENCE, "Ask Qwen."), Clip(SILENCE, "No name.")]
    assert count_names(["Qwen"], clips, ["Ask Qwen", "Ask Qwens", "Qwen"]) == "1 of 2"


def test_word_error_rate_ignores_case_and_punctuation() -> None:
    clips = [Clip(SILENCE, "IT'S A LONG DAY")]
    assert word_error_rate(clips, ["It's a long day."]) == 0
    assert word_error_rate(clips, ["It's a day."]) == pytest.approx(25)


def test_name_lists_do_not_overlap() -> None:
    assert not set(TUNING_NAMES) & set(longer_list(1000))
    assert len(set(longer_list(1000))) == 1000
    assert longer_list(20) == list(TEST_NAMES)
