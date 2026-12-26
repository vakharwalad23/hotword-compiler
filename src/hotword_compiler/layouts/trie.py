"""Layout with one LSTM unit per trie node, for short lists."""

from hotword_compiler.graph import (
    ACTIVE,
    GATE,
    INPUT,
    Gates,
    Weights,
    pad,
    widen_joint,
    widen_lstm,
)
from hotword_compiler.trie import ROOT, Boosts, Trie

# New units stay shut until an input opens them, and forget at every step.
IDLE = Gates(input=-GATE, output=GATE, forget=-GATE, cell=GATE)


def extra_units(trie: Trie) -> int:
    """Count the LSTM units this layout adds; there are never more pieces than nodes."""
    return len(trie)


def widen(base: Weights, trie: Trie, boosts: Boosts) -> Weights:
    """Add units that track which trie nodes are active."""
    old = base.hidden
    hidden = old + extra_units(trie)
    column = {piece: old + i for i, piece in enumerate(sorted(set(trie.pieces)))}
    inputs = old + len(column)

    embedding = pad(base.embedding, (base.vocab, inputs))
    lstm1 = widen_lstm(base.lstm1, inputs, hidden, IDLE)
    for piece, unit in column.items():
        embedding[piece, unit] = 1.0
        lstm1.w[INPUT, unit, unit] = 2 * GATE

    lstm2 = widen_lstm(base.lstm2, hidden, hidden, IDLE)
    for node, (piece, parent) in enumerate(zip(trie.pieces, trie.parents, strict=True)):
        lstm2.w[INPUT, old + node, column[piece]] = 2 * GATE / ACTIVE
        if parent != ROOT:
            lstm2.r[INPUT, old + node, old + parent] = 2 * GATE / ACTIVE
            lstm2.b[0, INPUT, old + node] = -3 * GATE

    encoder, prediction, output = widen_joint(base, trie, boosts, hidden)
    for unit, node in enumerate(trie.inner_nodes(), start=old):
        prediction.weight[old + node, unit] = 1 / ACTIVE
    return Weights(embedding, lstm1, lstm2, encoder, prediction, output)
