"""Decode many clips at once with the same rules as `greedy_decode`."""

from collections.abc import Sequence

import numpy as np

from hotword_compiler.decode import MAX_SYMBOLS, Bias, Decoder
from hotword_compiler.trie import FloatArray


def batch_decode(
    decoder: Decoder, clips: Sequence[FloatArray], biases: Sequence[Bias] | None = None
) -> list[list[int]]:
    """Return the tokens of each clip, optionally adding one bias per clip."""
    blank = decoder.blank
    tokens: list[list[int]] = [[] for _ in clips]
    # Copies, because the initial states are one shared array.
    hidden, cell = (part.copy() for part in decoder.initial_state(len(clips)))
    last = np.full(len(clips), blank)
    time, symbols = np.zeros_like(last), np.zeros_like(last)
    lengths = np.array([len(frames) for frames in clips])
    bonus = np.zeros((len(clips), blank + 1), np.float32)
    if biases:
        bonus[:] = [bias([]) for bias in biases]

    while (active := np.flatnonzero(time < lengths)).size:
        frames = np.stack([clips[i][time[i]] for i in active.tolist()])
        state = hidden[:, active], cell[:, active]
        scores, (next_hidden, next_cell) = decoder.step_batch(frames, last[active].tolist(), state)
        token = np.argmax(scores[:, : blank + 1] + bonus[active], axis=1)
        duration = np.argmax(scores[:, blank + 1 :], axis=1)

        wrote = token != blank
        writers = active[wrote]
        hidden[:, writers], cell[:, writers] = next_hidden[:, wrote], next_cell[:, wrote]
        last[writers] = token[wrote]
        symbols[writers] += 1
        for i in writers.tolist():
            tokens[i].append(int(last[i]))
            if biases:
                bonus[i] = biases[i](tokens[i])

        stuck = (duration == 0) & (~wrote | (symbols[active] == MAX_SYMBOLS))
        duration[stuck] = 1
        time[active] += duration
        symbols[active[duration > 0]] = 0
    return tokens
