"""Trie of hotword pieces and the reference bonus every layout must reproduce."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]

ROOT = -1


@dataclass(frozen=True)
class Boosts:
    """Score added to pieces that start a hotword and to pieces that continue one."""

    first: float = 0.0
    follow: float = 8.0


class Trie:
    """Hotwords as paths of token pieces; a child always has a higher number than its parent."""

    def __init__(self, hotwords: Iterable[Sequence[int]]) -> None:
        """Insert every hotword, sharing common prefixes."""
        self.parents: list[int] = []
        self.pieces: list[int] = []
        self.children: dict[int, dict[int, int]] = {ROOT: {}}
        for hotword in hotwords:
            node = ROOT
            for piece in hotword:
                node = self._child(node, piece)

    def _child(self, node: int, piece: int) -> int:
        """Return the child of a node for a piece, creating it if needed."""
        if piece not in self.children[node]:
            new = len(self.pieces)
            self.parents.append(node)
            self.pieces.append(piece)
            self.children[node][piece] = new
            self.children[new] = {}
        return self.children[node][piece]

    def __len__(self) -> int:
        """Count the nodes, without the root."""
        return len(self.pieces)

    def inner_nodes(self) -> list[int]:
        """List the nodes that have children, without the root."""
        return [node for node in range(len(self)) if self.children[node]]

    def newest_first(self, node: int) -> list[int]:
        """Spell the path to a node, last piece first."""
        path = []
        while node != ROOT:
            path.append(self.pieces[node])
            node = self.parents[node]
        return path

    def advance(self, active: Sequence[int], piece: int) -> list[int]:
        """Return the nodes that are active after one more piece."""
        candidates = [*active, ROOT]
        return [self.children[n][piece] for n in candidates if piece in self.children[n]]


def reference_bonus(trie: Trie, history: Iterable[int], boosts: Boosts, size: int) -> FloatArray:
    """Compute the bonus for each of the first `size` outputs after a token history."""
    active: list[int] = []
    for piece in history:
        active = trie.advance(active, piece)
    bonus = np.zeros(size, np.float32)
    bonus[list(trie.children[ROOT])] += boosts.first
    for node in active:
        bonus[list(trie.children[node])] += boosts.follow
    return bonus
