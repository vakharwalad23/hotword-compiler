import numpy as np
import onnx
import pytest
from batch import batch_decode

from hotword_compiler.decode import Bias, Decoder, greedy_decode
from hotword_compiler.trie import Boosts, Trie, reference_bonus

LENGTHS = (1, 40, 7, 0, 23)
BLANK = 27


def clips() -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    return [rng.normal(size=(length, 6)).astype(np.float32) for length in LENGTHS]


def bias_for(hotword: list[int]) -> Bias:
    trie, boosts = Trie([hotword]), Boosts(first=3.0, follow=8.0)
    return lambda history: reference_bonus(trie, history, boosts, BLANK + 1)


def test_batch_agrees_with_one_clip_at_a_time(tiny_model: onnx.ModelProto) -> None:
    decoder = Decoder(tiny_model.SerializeToString())
    single = [greedy_decode(decoder, frames).tokens for frames in clips()]
    assert batch_decode(decoder, clips()) == single
    assert len({len(tokens) for tokens in single}) > 2


def test_each_clip_has_its_own_bias(tiny_model: onnx.ModelProto) -> None:
    decoder = Decoder(tiny_model.SerializeToString())
    biases = [bias_for([i + 1, i + 2, i + 3]) for i in range(len(LENGTHS))]
    single = [
        greedy_decode(decoder, frames, bias).tokens
        for frames, bias in zip(clips(), biases, strict=True)
    ]
    assert batch_decode(decoder, clips(), biases) == single
    assert single != batch_decode(decoder, clips())


@pytest.mark.parametrize("duration", [0, 2])
def test_blank_and_symbol_limit_follow_the_same_rules(
    tiny_model: onnx.ModelProto, duration: int
) -> None:
    bias = next(t for t in tiny_model.graph.initializer if t.name == "out_b")
    values = onnx.numpy_helper.to_array(bias).copy()
    values[BLANK + 1 + duration] += 100
    bias.CopyFrom(onnx.numpy_helper.from_array(values, "out_b"))
    decoder = Decoder(tiny_model.SerializeToString())
    single = [greedy_decode(decoder, frames).tokens for frames in clips()]
    assert batch_decode(decoder, clips()) == single
