import pytest
from name_scores import Tally, find_names, interval, normalize, rate, score, total


def names_in(spoken: str, text: str, *names: str) -> tuple[int, int, int]:
    tally = score(spoken, text, names)
    return tally.spoken, tally.found, tally.false


def test_normalize_drops_marks_and_fillers() -> None:
    assert normalize("Uh, it's <unk> Q3-2021 [inaudible] um!") == ("it", "s", "q3", "2021")


def test_a_name_inside_a_longer_name_counts_once() -> None:
    names = "Toshiba", "Toshiba Corporation"
    words = normalize("Toshiba Corporation and Toshiba")
    assert find_names(words, names) == [range(0, 2), range(3, 4)]
    assert names_in("Toshiba Corporation", "Toshiba Corporation", *names) == (1, 1, 0)
    assert names_in("Toshiba Corporation", "Toshiba", *names) == (1, 0, 1)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Citi and Citi", (2, 2, 0)),
        ("Citi and city", (2, 1, 0)),
        ("Citi and Citi Citi", (2, 2, 1)),
    ],
)
def test_a_repeated_name_counts_up_to_the_reference(
    text: str, expected: tuple[int, int, int]
) -> None:
    assert names_in("Citi and Citi", text, "Citi") == expected


@pytest.mark.parametrize(
    ("name", "text"),
    [("Trip.com", "at trip com, now"), ("GP500", "at gp500 now"), ("O'Neil", "at O'Neil. Now")],
)
def test_punctuation_and_digits_are_normalized(name: str, text: str) -> None:
    assert names_in(f"at {name} now", text, name) == (1, 1, 0)
    assert score(f"at {name} now", text, [name]).errors == 0


def test_a_name_without_letters_is_ignored() -> None:
    assert names_in("one two", "one two", "...") == (0, 0, 0)


def test_a_false_name_is_an_error_on_other_words() -> None:
    assert score("the city is big", "the Citi is big", ["Citi"]) == Tally(
        spoken=0, found=0, false=1, words=4, errors=1, other_words=4, other_errors=1
    )


def test_errors_on_a_name_are_not_errors_on_other_words() -> None:
    tally = score("ask Credit Suisse now", "ask credit sweets now please", ["Credit Suisse"])
    assert tally == Tally(
        spoken=1, found=0, false=0, words=4, errors=2, other_words=2, other_errors=1
    )


def test_an_empty_transcript_misses_everything() -> None:
    assert score("ask Citi now", "", ["Citi"]) == Tally(
        spoken=1, found=0, false=0, words=3, errors=3, other_words=2, other_errors=2
    )


def test_an_empty_reference_counts_inserted_words() -> None:
    assert score("[inaudible]", "ask Citi", ["Citi"]) == Tally(
        spoken=0, found=0, false=1, words=0, errors=2, other_words=0, other_errors=2
    )


def test_rates_use_the_summed_counts() -> None:
    summed = total([Tally(1, 1, 0, 10, 1, 9, 1), Tally(3, 1, 2, 30, 7, 27, 5)])
    assert summed == Tally(4, 2, 2, 40, 8, 36, 6)
    assert rate(summed, "names found") == 50
    assert rate(summed, "WER, all words") == 20


def test_interval_resamples_whole_calls() -> None:
    before = [Tally(2, 0, 0, 10, 0, 8, 0)] * 4
    after = [Tally(2, found, 0, 10, 0, 8, 0) for found in (2, 0, 2, 0)]
    # Both calls find half of their names, so only a draw of single clips could vary.
    assert interval(before, after, ["a", "a", "b", "b"], "names found") == (50, 50)
