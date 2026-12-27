"""Find the decoder tensors in an ONNX graph, widen them and write them back."""

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import onnx
from onnx import numpy_helper

from hotword_compiler.trie import ROOT, Boosts, FloatArray, Trie

# Large enough to saturate a float32 sigmoid, small enough to keep sums exact.
GATE = 40.0
ACTIVE = float(np.tanh(1.0))

COMPILED_KEY = "hotword_compiler.layout"
RESHAPES = {"Cast", "Identity", "Squeeze", "Transpose", "Unsqueeze"}


class GraphError(ValueError):
    """A model whose graph is not a plain Parakeet TDT decoder."""


class Gates(NamedTuple):
    """One value per LSTM gate, in ONNX order."""

    input: float
    output: float
    forget: float
    cell: float


# Indices of the gates in the first axis of the LSTM tensors.
INPUT, OUTPUT, FORGET, CELL = range(4)


@dataclass
class Lstm:
    """LSTM tensors split by gate: w [4, H, in], r [4, H, H], b [2, 4, H]."""

    w: FloatArray
    r: FloatArray
    b: FloatArray


@dataclass
class Linear:
    """A MatMul weight [in, out] and the bias added after it."""

    weight: FloatArray
    bias: FloatArray


@dataclass
class Weights:
    """Every decoder tensor that a layout may widen."""

    embedding: FloatArray
    lstm1: Lstm
    lstm2: Lstm
    encoder: Linear
    prediction: Linear
    output: Linear

    @property
    def vocab(self) -> int:
        """Number of tokens, blank included."""
        return int(self.embedding.shape[0])

    @property
    def hidden(self) -> int:
        """LSTM state size."""
        return int(self.lstm1.r.shape[1])


class _Walker:
    """Follows tensors upstream through a graph."""

    def __init__(self, graph: onnx.GraphProto) -> None:
        self.graph = graph
        self.producer = {name: node for node in graph.node for name in node.output}
        self.initializers = {tensor.name for tensor in graph.initializer}

    def source(self, tensor: str) -> onnx.NodeProto | None:
        """Return the node that computes a tensor, looking through reshapes."""
        node = self.producer.get(tensor)
        while node is not None and node.op_type in RESHAPES:
            node = self.producer.get(node.input[0])
        return node

    def nodes(self, op_type: str, count: int) -> list[onnx.NodeProto]:
        """Return all nodes of a type, requiring an exact count."""
        found = [node for node in self.graph.node if node.op_type == op_type]
        _require(len(found) == count, f"expected {count} {op_type} nodes, found {len(found)}")
        return found

    def linear(self, tensor: str) -> tuple[str, str, str]:
        """Return the weight, bias and input of the linear layer that computes a tensor."""
        add = self.source(tensor)
        _require(add is not None and add.op_type == "Add", f"{tensor} is not a MatMul plus bias")
        assert add is not None
        biases = [name for name in add.input if name in self.initializers]
        _require(len(biases) == 1, f"{add.name} does not add one constant bias")
        product = next(name for name in add.input if name != biases[0])
        matmul = self.source(product)
        _require(
            matmul is not None
            and matmul.op_type == "MatMul"
            and matmul.input[1] in self.initializers,
            f"{add.name} does not follow a MatMul with a constant weight",
        )
        assert matmul is not None
        return matmul.input[1], biases[0], matmul.input[0]


def _require(condition: bool, problem: str) -> None:
    """Raise a GraphError when the graph is not what we expect."""
    if not condition:
        raise GraphError(f"unexpected decoder graph: {problem}")


def _lstm_names(node: onnx.NodeProto) -> list[str]:
    """Return the W, R and B tensor names of a plain forward LSTM."""
    options = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    options.pop("hidden_size", None)
    plain = options.pop("direction", b"forward") == b"forward" and not options
    _require(plain and len(node.input) == 7, f"{node.name} is not a plain LSTM with initial states")
    return list(node.input[1:4])


def find_tensors(graph: onnx.GraphProto) -> list[str]:
    """Name the tensors in the order embedding, LSTM 1, LSTM 2, encoder, prediction, output."""
    walk = _Walker(graph)
    (gather,) = walk.nodes("Gather", 1)
    lstms = walk.nodes("LSTM", 2)
    first = next((n for n in lstms if walk.source(n.input[0]) is gather), None)
    second = next((n for n in lstms if first and walk.source(n.input[0]) is first), None)
    if first is None or second is None:
        raise GraphError("unexpected decoder graph: the LSTMs are not stacked on the embedding")

    walk.nodes("MatMul", 3)
    (relu,) = walk.nodes("Relu", 1)
    logits = [o.name for o in graph.output if getattr(walk.source(o.name), "op_type", "") == "Add"]
    _require(len(logits) == 1, f"expected 1 score output, found {len(logits)}")
    output_w, output_b, activation = walk.linear(logits[0])
    _require(walk.source(activation) is relu, "the output layer does not follow the ReLU")
    joint = walk.source(relu.input[0])
    if joint is None or joint.op_type != "Add":
        raise GraphError("unexpected decoder graph: the ReLU does not follow a sum")

    branches = [walk.linear(name) for name in joint.input]
    prediction = [b for b in branches if walk.source(b[2]) is second]
    encoder = [b for b in branches if walk.source(b[2]) is None]
    _require(len(prediction) == len(encoder) == 1, "the joint does not add encoder and prediction")

    names = [gather.input[0], *_lstm_names(first), *_lstm_names(second)]
    names += [*encoder[0][:2], *prediction[0][:2], output_w, output_b]
    uses = [name for node in graph.node for name in node.input]
    _require(all(uses.count(n) == 1 for n in names), "a weight is shared between nodes")
    _require(walk.initializers.issuperset(names), "a weight is not stored as an initializer")
    return names


def read_weights(model: onnx.ModelProto) -> Weights:
    """Read the decoder tensors of a model that has not been compiled yet."""
    if any(prop.key == COMPILED_KEY for prop in model.metadata_props):
        raise GraphError("this model already has hotwords; compile from the original model")
    stored = {tensor.name: tensor for tensor in model.graph.initializer}
    arrays = [numpy_helper.to_array(stored[name]) for name in find_tensors(model.graph)]
    _require(all(a.dtype == np.float32 for a in arrays), "the weights are not float32")
    embedding, w1, r1, b1, w2, r2, b2, enc_w, enc_b, pred_w, pred_b, out_w, out_b = arrays
    _check_shapes(arrays)
    return Weights(
        embedding,
        _split_gates(w1, r1, b1),
        _split_gates(w2, r2, b2),
        Linear(enc_w, enc_b),
        Linear(pred_w, pred_b),
        Linear(out_w, out_b),
    )


def _check_shapes(arrays: Sequence[FloatArray]) -> None:
    """Require one common width for the embedding, both LSTM layers and the joint."""
    vocab, width = arrays[0].shape
    frame, scores = arrays[7].shape[0], arrays[12].shape[0]
    lstm = [(1, 4 * width, width), (1, 4 * width, width), (1, 8 * width)]
    expected = [(vocab, width), *lstm, *lstm]
    expected += [(frame, width), (width,), (width, width), (width,), (width, scores), (scores,)]
    actual = [array.shape for array in arrays]
    _require(actual == expected, f"tensor shapes are {actual}, expected {expected}")
    _require(scores > vocab, "the output has no duration scores")


def _split_gates(w: FloatArray, r: FloatArray, b: FloatArray) -> Lstm:
    """Give each gate its own axis."""
    hidden = r.shape[2]
    return Lstm(w.reshape(4, hidden, -1), r.reshape(4, hidden, hidden), b.reshape(2, 4, hidden))


def _join_gates(lstm: Lstm) -> list[FloatArray]:
    """Undo _split_gates."""
    hidden = lstm.r.shape[1]
    w, r = lstm.w.reshape(1, 4 * hidden, -1), lstm.r.reshape(1, 4 * hidden, hidden)
    return [w, r, lstm.b.reshape(1, 8 * hidden)]


def write_weights(model: onnx.ModelProto, weights: Weights, layout: str) -> onnx.ModelProto:
    """Return a copy of the model that holds the widened tensors."""
    arrays = [weights.embedding, *_join_gates(weights.lstm1), *_join_gates(weights.lstm2)]
    for linear in (weights.encoder, weights.prediction, weights.output):
        arrays += [linear.weight, linear.bias]
    widened = dict(zip(find_tensors(model.graph), arrays, strict=True))

    compiled = copy.deepcopy(model)
    for tensor in compiled.graph.initializer:
        if tensor.name in widened:
            tensor.CopyFrom(numpy_helper.from_array(widened[tensor.name], tensor.name))
    _resize_states(compiled.graph, weights.hidden)
    # Stored intermediate shapes describe the old widths.
    del compiled.graph.value_info[:]
    compiled.metadata_props.add(key=COMPILED_KEY, value=layout)
    return compiled


def _resize_states(graph: onnx.GraphProto, hidden: int) -> None:
    """Set the new state size on the LSTM nodes and on the state inputs and outputs."""
    lstms = [node for node in graph.node if node.op_type == "LSTM"]
    sizes = [a for node in lstms for a in node.attribute if a.name == "hidden_size"]
    old = sizes[0].i
    for size in sizes:
        size.i = hidden
    shapes = [value.type.tensor_type.shape.dim for value in [*graph.input, *graph.output]]
    states = [s for s in shapes if len(s) == 3 and s[0].dim_value == 2 and s[2].dim_value == old]
    _require(len(states) == 4, f"expected 4 state inputs and outputs, found {len(states)}")
    for state in states:
        state[2].dim_value = hidden


def pad(array: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """Copy an array into the low corner of a larger array of zeros."""
    out = np.zeros(shape, np.float32)
    out[tuple(slice(size) for size in array.shape)] = array
    return out


def widen_lstm(lstm: Lstm, inputs: int, hidden: int, idle: Gates) -> Lstm:
    """Add units with zero weights and the given gate biases."""
    old = lstm.r.shape[1]
    b = pad(lstm.b, (2, 4, hidden))
    b[0, :, old:] = np.array(idle, np.float32)[:, None]
    return Lstm(pad(lstm.w, (4, hidden, inputs)), pad(lstm.r, (4, hidden, hidden)), b)


def widen_joint(
    base: Weights, trie: Trie, boosts: Boosts, hidden: int
) -> tuple[Linear, Linear, Linear]:
    """Add one ReLU unit per inner node that boosts the children of that node and blank."""
    inner = trie.inner_nodes()
    old = base.output.weight.shape[0]
    joint, scores = old + len(inner), base.output.bias.shape[0]
    encoder = Linear(
        pad(base.encoder.weight, (base.encoder.weight.shape[0], joint)),
        pad(base.encoder.bias, (joint,)),
    )
    prediction = Linear(
        pad(base.prediction.weight, (hidden, joint)), pad(base.prediction.bias, (joint,))
    )
    output = Linear(pad(base.output.weight, (joint, scores)), base.output.bias.copy())
    for unit, node in enumerate(inner, start=old):
        output.weight[unit, list(trie.children[node])] = boosts.follow
        output.weight[unit, base.vocab - 1] = boosts.blank
    output.bias[list(trie.children[ROOT])] += boosts.first
    return encoder, prediction, output
