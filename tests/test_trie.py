import numpy as np
import pytest

from hotword_compiler.trie import Boosts, Trie, reference_bonus

BOOSTS = Boosts(first=1.0, follow=8.0)


def bonus(hotwords: list[list[int]], history: list[int]) -> dict[int, float]:
    values = reference_bonus(Trie(hotwords), history, BOOSTS, 10)
    return {int(i): float(values[i]) for i in np.flatnonzero(values)}


def test_shared_first_piece_uses_one_node() -> None:
    trie = Trie([[1, 2, 3], [1, 4]])
    assert len(trie) == 4
    assert trie.inner_nodes() == [0, 1]
    assert trie.newest_first(2) == [3, 2, 1]


@pytest.mark.parametrize(
    ("hotwords", "history", "expected"),
    [
        ([[1, 2, 3], [1, 4]], [], {1: 1}),
        ([[1, 2, 3], [1, 4]], [1], {1: 1, 2: 8, 4: 8}),
        ([[1, 2, 3], [1, 4]], [1, 4], {1: 1}),
        ([[1, 2], [1, 2, 3]], [1, 2], {1: 1, 3: 8}),
        ([[1, 1, 2]], [1, 1], {1: 1 + 8, 2: 8}),
        ([[1, 1, 2]], [1, 1, 1], {1: 1 + 8, 2: 8}),
        ([[1, 2, 3], [2, 3]], [1, 2], {1: 1, 2: 1, 3: 16}),
        ([[5]], [5], {5: 1}),
        ([[1, 2, 3]], [1, 9, 2], {1: 1}),
    ],
    ids=[
        "start",
        "shared-first-piece",
        "finished-name",
        "name-is-prefix",
        "repeated-piece",
        "repeated-piece-again",
        "two-active-nodes",
        "single-piece",
        "broken-match",
    ],
)
def test_reference_bonus(
    hotwords: list[list[int]], history: list[int], expected: dict[int, float]
) -> None:
    assert bonus(hotwords, history) == expected


@pytest.mark.parametrize(
    ("hotwords", "history", "expected"),
    [
        ([[1, 2, 3]], [], 0),
        ([[1, 2, 3]], [1], 3),
        ([[1, 2, 3], [2, 4]], [1, 2], 6),
        ([[1, 2, 3]], [1, 2, 3], 0),
        ([[1, 2, 3], [2, 3]], [1, 2, 3], 0),
        ([[1, 2, 3], [3, 4]], [1, 2, 3], 3),
    ],
    ids=[
        "no-active-node",
        "one-active-node",
        "two-active-nodes",
        "finished-name",
        "two-finished-names",
        "finished-name-starts-another",
    ],
)
def test_blank_bonus_counts_names_in_progress(
    hotwords: list[list[int]], history: list[int], expected: float
) -> None:
    values = reference_bonus(Trie(hotwords), history, Boosts(blank=3.0), 10)
    assert values[-1] == expected


@pytest.mark.parametrize("blank", [-1.0, 8.0, 9.0, float("nan")])
def test_blank_boost_out_of_range_is_refused(blank: float) -> None:
    with pytest.raises(ValueError, match="blank boost"):
        Boosts(follow=8.0, blank=blank)


@pytest.mark.parametrize("blank", [0.0, 7.5])
def test_blank_boost_in_range_is_accepted(blank: float) -> None:
    assert Boosts(follow=8.0, blank=blank).blank == blank
