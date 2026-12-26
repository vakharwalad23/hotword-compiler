"""Compare the scores of a compiled model with the reference bonus."""

from collections.abc import Sequence

import numpy as np

from hotword_compiler.decode import Bias, Decoder
from hotword_compiler.trie import ROOT, FloatArray, Trie

TOLERANCE = 0.001
FOLLOW_RATE = 0.8


def random_history(trie: Trie, blank: int, steps: int, seed: int = 0) -> list[int]:
    """Draw tokens that mostly walk along hotwords and sometimes jump to any token."""
    rng = np.random.default_rng(seed)
    history: list[int] = []
    node = ROOT
    for _ in range(steps):
        children = list(trie.children[node].items())
        if children and rng.random() < FOLLOW_RATE:
            piece, node = children[rng.integers(len(children))]
        else:
            piece, node = int(rng.integers(blank)), ROOT
        history.append(piece)
    return history


def largest_difference(
    original: Decoder, compiled: Decoder, bias: Bias, history: Sequence[int]
) -> float:
    """Return the largest gap between compiled scores and original scores plus bias."""
    rng = np.random.default_rng(0)
    states = original.initial_state(), compiled.initial_state()
    worst = 0.0
    for step, last in enumerate([original.blank, *history]):
        frame = rng.normal(size=original.frame_size).astype(np.float32)
        expected, state = original.step(frame, last, states[0])
        actual, compiled_state = compiled.step(frame, last, states[1])
        states = state, compiled_state
        _require_finite(expected, "original", step)
        _require_finite(actual, "compiled", step)
        expected[: original.blank + 1] += bias(history[:step])
        worst = max(worst, float(np.abs(actual - expected).max()))
    return worst


def _require_finite(scores: FloatArray, name: str, step: int) -> None:
    """Reject scores that would make a comparison meaningless."""
    if not np.isfinite(scores).all():
        raise ValueError(f"the {name} model gives NaN or infinite scores at step {step}")
