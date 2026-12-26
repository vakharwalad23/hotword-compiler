"""Layout with a shift register of piece codes, for long lists."""

import numpy as np

from hotword_compiler.graph import (
    ACTIVE,
    CELL,
    GATE,
    Gates,
    Weights,
    widen_joint,
    widen_lstm,
)
from hotword_compiler.trie import Boosts, FloatArray, Trie

# New units take a fresh value at every step, so only the forget gate is shut.
IDLE = Gates(input=GATE, output=GATE, forget=-GATE, cell=0.0)
SEEDS = 50
MAX_OVERLAP = 0.5


def register_length(trie: Trie) -> int:
    """Return how many past pieces the longest inner path needs."""
    return max((len(trie.newest_first(node)) for node in trie.inner_nodes()), default=1)


def extra_units(trie: Trie, code_size: int) -> int:
    """Count the LSTM units this layout adds."""
    return register_length(trie) * code_size


def piece_codes(used: list[int], vocab: int, code_size: int) -> FloatArray:
    """Draw a random sign code per token until no token looks like a used piece."""
    blank = vocab - 1
    for seed in range(SEEDS):
        codes = np.zeros((vocab, code_size), np.float32)
        codes[:blank] = np.random.default_rng(seed).choice([-1.0, 1.0], size=(blank, code_size))
        overlap = codes[used] @ codes.T / code_size
        overlap[np.arange(len(used)), used] = -1.0
        if overlap.max(initial=-1.0) < MAX_OVERLAP:
            return codes
    raise ValueError(f"no codes of size {code_size} are distinct enough; raise the code size")


def widen(base: Weights, trie: Trie, boosts: Boosts, code_size: int) -> Weights:
    """Add units that remember the codes of the last pieces."""
    old = base.hidden
    hidden = old + extra_units(trie, code_size)
    paths = [trie.newest_first(node) for node in trie.inner_nodes()]
    codes = piece_codes(sorted({p for path in paths for p in path}), base.vocab, code_size)

    embedding = np.concatenate([base.embedding, codes], axis=1)
    newest = np.arange(old, old + code_size)
    lstm1 = widen_lstm(base.lstm1, old + code_size, hidden, IDLE)
    lstm1.w[CELL, newest, newest] = GATE

    lstm2 = widen_lstm(base.lstm2, hidden, hidden, IDLE)
    lstm2.w[CELL, newest, newest] = GATE
    older = np.arange(old + code_size, hidden)
    lstm2.r[CELL, older, older - code_size] = GATE

    encoder, prediction, output = widen_joint(base, trie, boosts, hidden)
    for unit, path in enumerate(paths, start=old):
        prediction.bias[unit] = -2 * (len(path) - 0.5)
        prediction.weight[old : old + len(path) * code_size, unit] = (
            2 * codes[path].ravel() / (code_size * ACTIVE)
        )
    return Weights(embedding, lstm1, lstm2, encoder, prediction, output)
