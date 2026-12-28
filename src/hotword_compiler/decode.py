"""Run the speech model and decode it with a plain greedy TDT loop."""

import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from hotword_compiler.trie import FloatArray

SAMPLE_RATE = 16000
MAX_SYMBOLS = 10
DURATIONS = 5

State = tuple[FloatArray, FloatArray]
Bias = Callable[[Sequence[int]], FloatArray]


def _session(model: Path | bytes) -> ort.InferenceSession:
    """Open a model on the CPU."""
    source = model if isinstance(model, bytes) else str(model)
    return ort.InferenceSession(source, providers=["CPUExecutionProvider"])


class Encoder:
    """Turns audio into encoder frames."""

    def __init__(self, features: Path, encoder: Path) -> None:
        """Open the feature extractor and the encoder."""
        self._features = _session(features)
        self._encoder = _session(encoder)

    def __call__(self, audio: FloatArray) -> FloatArray:
        """Return the frames [time, size] of a 16 kHz mono clip."""
        length = np.array([audio.size], np.int64)
        features, frames = self._features.run(
            None, {"waveforms": audio[None], "waveforms_lens": length}
        )
        encoded, lengths = self._encoder.run(None, {"audio_signal": features, "length": frames})
        result: FloatArray = encoded[0].T[: lengths[0]]
        return result


class Decoder:
    """The prediction and joint networks, one step at a time."""

    def __init__(self, model: Path | bytes) -> None:
        """Open a decoder and read its sizes from the model."""
        self._run = _session(model)
        inputs = {i.name: i.shape for i in self._run.get_inputs()}
        self.frame_size: int = inputs["encoder_outputs"][1]
        self.state_size: int = inputs["input_states_1"][2]
        self.blank: int = self._run.get_outputs()[0].shape[3] - DURATIONS - 1

    def initial_state(self, batch: int = 1) -> State:
        """Return the state before the first token."""
        zeros = np.zeros((2, batch, self.state_size), np.float32)
        return zeros, zeros

    def step(self, frame: FloatArray, last: int, state: State) -> tuple[FloatArray, State]:
        """Return the scores for one frame and the state after the last token."""
        scores, after = self.step_batch(frame[None], [last], state)
        return scores[0], after

    def step_batch(
        self, frames: FloatArray, last: Sequence[int], state: State
    ) -> tuple[FloatArray, State]:
        """Return the scores [batch, size] for one frame per clip and the states after them."""
        batch = len(frames)
        scores, _, hidden, cell = self._run.run(
            ["outputs", "prednet_lengths", "output_states_1", "output_states_2"],
            {
                "encoder_outputs": frames[:, :, None],
                "targets": np.array(last, np.int32)[:, None],
                "target_length": np.ones(batch, np.int32),
                "input_states_1": state[0],
                "input_states_2": state[1],
            },
        )
        return scores.reshape(batch, -1), (hidden, cell)


@dataclass(frozen=True)
class Transcript:
    """Emitted tokens, the frame each was written on, and the number of decoder steps."""

    tokens: list[int]
    frames: list[int]
    steps: int


def greedy_decode(decoder: Decoder, frames: FloatArray, bias: Bias | None = None) -> Transcript:
    """Decode encoder frames, optionally adding a bias that depends on the tokens so far."""
    tokens: list[int] = []
    written: list[int] = []
    blank = decoder.blank
    state, last = decoder.initial_state(), blank
    bonus = bias(tokens) if bias else 0.0
    time = steps = symbols = 0
    while time < len(frames):
        scores, next_state = decoder.step(frames[time], last, state)
        steps += 1
        token = int(np.argmax(scores[: blank + 1] + bonus))
        duration = int(np.argmax(scores[blank + 1 :]))
        if token != blank:
            tokens.append(token)
            written.append(time)
            state, last = next_state, token
            symbols += 1
            bonus = bias(tokens) if bias else 0.0
        if duration == 0 and (token == blank or symbols == MAX_SYMBOLS):
            duration = 1
        if duration:
            time += duration
            symbols = 0
    return Transcript(tokens, written, steps)


def read_wav(path: Path) -> FloatArray:
    """Read a 16 kHz mono 16-bit WAV file."""
    with wave.open(str(path), "rb") as clip:
        found = (clip.getframerate(), clip.getnchannels(), clip.getsampwidth())
        if found != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path} is not a 16 kHz mono 16-bit WAV file")
        samples = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
    return samples.astype(np.float32) / np.float32(32768)
