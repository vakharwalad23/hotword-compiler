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
