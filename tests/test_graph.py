import numpy as np
import onnx
import pytest
from onnx import numpy_helper

from hotword_compiler.graph import GraphError, find_tensors, read_weights, write_weights


def node(model: onnx.ModelProto, op_type: str) -> onnx.NodeProto:
    return next(n for n in model.graph.node if n.op_type == op_type)


def test_tensors_are_found_without_known_names(tiny_model: onnx.ModelProto) -> None:
    assert find_tensors(tiny_model.graph) == [
        *("table", "w0", "r0", "b0", "w1", "r1", "b1"),
        *("enc_w", "enc_b", "pred_w", "pred_b", "out_w", "out_b"),
    ]


def test_unchanged_weights_round_trip(tiny_model: onnx.ModelProto) -> None:
    copy = write_weights(tiny_model, read_weights(tiny_model), "trie")
    assert copy.graph == tiny_model.graph


def test_compiled_model_is_refused(tiny_model: onnx.ModelProto) -> None:
    copy = write_weights(tiny_model, read_weights(tiny_model), "trie")
    with pytest.raises(GraphError, match="already has hotwords"):
        read_weights(copy)


def test_missing_layer_is_reported(tiny_model: onnx.ModelProto) -> None:
    tiny_model.graph.node.remove(node(tiny_model, "LSTM"))
    with pytest.raises(GraphError, match="expected 2 LSTM nodes, found 1"):
        read_weights(tiny_model)


def test_swapped_activation_is_reported(tiny_model: onnx.ModelProto) -> None:
    node(tiny_model, "Relu").op_type = "Tanh"
    with pytest.raises(GraphError, match="expected 1 Relu"):
        read_weights(tiny_model)


def test_unusual_lstm_is_reported(tiny_model: onnx.ModelProto) -> None:
    node(tiny_model, "LSTM").attribute.add(name="clip", type=onnx.AttributeProto.FLOAT, f=1.0)
    with pytest.raises(GraphError, match="not a plain LSTM"):
        read_weights(tiny_model)


@pytest.mark.parametrize(
    ("array", "problem"),
    [(np.zeros((6, 9), np.float32), "tensor shapes"), (np.zeros((6, 8), np.float16), "float32")],
)
def test_unexpected_tensor_is_reported(
    tiny_model: onnx.ModelProto, array: np.ndarray, problem: str
) -> None:
    tensor = next(t for t in tiny_model.graph.initializer if t.name == "enc_w")
    tensor.CopyFrom(numpy_helper.from_array(array, "enc_w"))
    with pytest.raises(GraphError, match=problem):
        read_weights(tiny_model)
