import numpy as np
import onnx
import pytest
from onnx import numpy_helper

from hotword_compiler.decode import Decoder
from hotword_compiler.trie import Trie
from hotword_compiler.verify import largest_difference, random_history

BLANK = 27


def difference(first: onnx.ModelProto, second: onnx.ModelProto, bonus: float) -> float:
    return largest_difference(
        Decoder(first.SerializeToString()),
        Decoder(second.SerializeToString()),
        lambda _: np.full(BLANK + 1, bonus, np.float32),
        history=[1, 2, 3],
    )


def test_difference_is_the_missing_bonus(tiny_model: onnx.ModelProto) -> None:
    assert difference(tiny_model, tiny_model, 0.0) == 0.0
    assert difference(tiny_model, tiny_model, 0.5) == pytest.approx(0.5, abs=1e-5)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("name", ["original", "compiled"])
def test_non_finite_scores_are_rejected(tiny_model: onnx.ModelProto, bad: float, name: str) -> None:
    broken = onnx.ModelProto()
    broken.CopyFrom(tiny_model)
    bias = next(t for t in broken.graph.initializer if t.name == "out_b")
    values = numpy_helper.to_array(bias).copy()
    values[0] = bad
    bias.CopyFrom(numpy_helper.from_array(values, "out_b"))
    pair = (broken, tiny_model) if name == "original" else (tiny_model, broken)
    with pytest.raises(ValueError, match=f"{name} model gives NaN or infinite"):
        difference(*pair, 0.0)


def test_random_history_often_finishes_hotwords() -> None:
    history = random_history(Trie([[1, 2, 3]]), BLANK, 300)
    found = sum(history[i : i + 3] == [1, 2, 3] for i in range(298))
    assert len(history) == 300
    assert max(history) < BLANK
    assert found > 30
