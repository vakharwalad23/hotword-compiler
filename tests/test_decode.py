import wave
from pathlib import Path

import numpy as np
import onnx
import pytest

from hotword_compiler.decode import Decoder, State, greedy_decode, read_wav

BLANK = 3
Step = tuple[int, int]


class ScriptedDecoder(Decoder):
    """Plays back (token, duration) pairs and records what each step was given."""

    def __init__(self, script: list[Step]) -> None:
        self.script = iter(script)
        self.blank = BLANK
        self.seen: list[tuple[int, int, float]] = []

    def initial_state(self) -> State:
        return np.zeros(1, np.float32), np.zeros(1, np.float32)

    def step(self, frame: np.ndarray, last: int, state: State) -> tuple[np.ndarray, State]:
        self.seen.append((int(frame[0]), last, float(state[0][0])))
        token, duration = next(self.script)
        scores = np.zeros(BLANK + 1 + 5, np.float32)
        scores[token] = scores[BLANK + 1 + duration] = 1.0
        return scores, (state[0] + 1, state[1])


def frames(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.float32)[:, None]


def test_blank_keeps_the_state_and_always_moves() -> None:
    decoder = ScriptedDecoder([(1, 0), (BLANK, 0), (2, 2)])
    transcript = greedy_decode(decoder, frames(3))
    assert (transcript.tokens, transcript.frames) == ([1, 2], [0, 1])
    assert decoder.seen == [(0, BLANK, 0), (0, 1, 1), (1, 1, 1)]


def test_one_frame_emits_at_most_ten_symbols() -> None:
    decoder = ScriptedDecoder([(1, 0)] * 20)
    result = greedy_decode(decoder, frames(2))
    assert result.steps == len(result.tokens) == 20
    assert [frame for frame, _, _ in decoder.seen] == [0] * 10 + [1] * 10


def test_bias_sees_emitted_tokens_only() -> None:
    histories = []

    def bias(history: list[int]) -> np.ndarray:
        histories.append(list(history))
        return np.array([0, 0, 5, 0], np.float32) * (len(history) == 1)

    decoder = ScriptedDecoder([(1, 1), (BLANK, 1)])
    assert greedy_decode(decoder, frames(2), bias).tokens == [1, 2]
    assert histories == [[], [1], [1, 2]]


def test_sizes_come_from_the_model(tiny_model: onnx.ModelProto) -> None:
    decoder = Decoder(tiny_model.SerializeToString())
    assert (decoder.frame_size, decoder.state_size, decoder.blank) == (6, 8, 27)


@pytest.mark.parametrize("rate", [16000, 8000])
def test_read_wav_requires_16_khz(tmp_path: Path, rate: int) -> None:
    path = tmp_path / "clip.wav"
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(np.array([0, -32768], "<i2").tobytes())
    if rate == 16000:
        assert read_wav(path).tolist() == [0.0, -1.0]
    else:
        with pytest.raises(ValueError, match="not a 16 kHz"):
            read_wav(path)
