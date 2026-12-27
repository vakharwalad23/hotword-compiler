"""A tiny decoder with the same graph shape as the real one, and a tokenizer to match."""

import string
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, decoders, models, normalizers

WIDTH, FRAME, DURATIONS = 8, 6, 5
LETTERS = {letter: i for i, letter in enumerate(string.ascii_lowercase, start=1)}
BLANK = len(LETTERS) + 1
# A capital is split into its small letter and "x", so a variant gets different pieces.
CAPITALS = {letter.upper(): f"{letter}x" for letter in "abc"}


def _constant(name: str, values: list[int]) -> onnx.NodeProto:
    return helper.make_node(
        "Constant", [], [name], value=numpy_helper.from_array(np.array(values, np.int64))
    )


def _lstm(layer: int, source: str) -> list[onnx.NodeProto]:
    """Build one LSTM layer that reads its slice of the shared states."""
    n = str(layer)
    return [
        _constant(f"start{n}", [layer]),
        _constant(f"end{n}", [layer + 1]),
        *(
            helper.make_node(
                "Slice", [f"input_states_{s}", f"start{n}", f"end{n}", "zero"], [f"s{s}_{n}"]
            )
            for s in (1, 2)
        ),
        helper.make_node(
            "LSTM",
            [source, f"w{n}", f"r{n}", f"b{n}", "", f"s1_{n}", f"s2_{n}"],
            [f"y{n}", f"h{n}", f"c{n}"],
            hidden_size=WIDTH,
        ),
        helper.make_node("Squeeze", [f"y{n}", "one"], [f"seq{n}"]),
    ]


def _nodes() -> list[onnx.NodeProto]:
    node = helper.make_node
    return [
        _constant("zero", [0]),
        _constant("one", [1]),
        _constant("two", [2]),
        node("Cast", ["targets"], ["ids"], to=TensorProto.INT64),
        node("Gather", ["table", "ids"], ["embedded"]),
        node("Transpose", ["embedded"], ["seq"], perm=[1, 0, 2]),
        *_lstm(0, "seq"),
        *_lstm(1, "seq0"),
        node("Concat", ["h0", "h1"], ["output_states_1"], axis=0),
        node("Concat", ["c0", "c1"], ["output_states_2"], axis=0),
        node("Transpose", ["encoder_outputs"], ["frames"], perm=[0, 2, 1]),
        node("Transpose", ["seq1"], ["predicted"], perm=[1, 0, 2]),
        node("MatMul", ["frames", "enc_w"], ["enc_m"]),
        node("Add", ["enc_b", "enc_m"], ["enc"]),
        node("MatMul", ["predicted", "pred_w"], ["pred_m"]),
        node("Add", ["pred_b", "pred_m"], ["pred"]),
        node("Unsqueeze", ["enc", "two"], ["enc4"]),
        node("Unsqueeze", ["pred", "one"], ["pred4"]),
        node("Add", ["enc4", "pred4"], ["joint"]),
        node("Relu", ["joint"], ["active"]),
        node("MatMul", ["active", "out_w"], ["out_m"]),
        node("Add", ["out_b", "out_m"], ["outputs"]),
        node("Identity", ["target_length"], ["prednet_lengths"]),
    ]


@pytest.fixture
def tiny_model() -> onnx.ModelProto:
    """Build the tiny decoder with random weights."""
    rng = np.random.default_rng(0)
    scores = BLANK + 1 + DURATIONS
    shapes = {
        "table": (BLANK + 1, WIDTH),
        **{f"{t}{n}": (1, 4 * WIDTH, WIDTH) for t in "wr" for n in (0, 1)},
        **{f"b{n}": (1, 8 * WIDTH) for n in (0, 1)},
        "enc_w": (FRAME, WIDTH),
        "enc_b": (WIDTH,),
        "pred_w": (WIDTH, WIDTH),
        "pred_b": (WIDTH,),
        "out_w": (WIDTH, scores),
        "out_b": (scores,),
    }
    weights = [
        numpy_helper.from_array(rng.normal(size=shape).astype(np.float32), name)
        for name, shape in shapes.items()
    ]
    value = helper.make_tensor_value_info
    real, whole = TensorProto.FLOAT, TensorProto.INT32
    states = [2, "batch", WIDTH]
    inputs = [
        value("encoder_outputs", real, ["batch", FRAME, "time"]),
        value("targets", whole, ["batch", "tokens"]),
        value("target_length", whole, ["batch"]),
        value("input_states_1", real, states),
        value("input_states_2", real, states),
    ]
    outputs = [
        value("outputs", real, ["batch", "time", "tokens", scores]),
        value("prednet_lengths", whole, ["batch"]),
        value("output_states_1", real, states),
        value("output_states_2", real, states),
    ]
    graph = helper.make_graph(_nodes(), "tiny", inputs, outputs, weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    return model


@pytest.fixture
def tiny_dir(tmp_path: Path, tiny_model: onnx.ModelProto) -> Path:
    """Write the tiny decoder and a letter tokenizer the way the download script lays them out."""
    onnx.save(tiny_model, tmp_path / "decoder_joint-model.onnx")
    tokenizer = Tokenizer(models.BPE({"<unk>": 0, **LETTERS}, [], unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence(
        [
            normalizers.Replace("\ufeff", ""),
            *(normalizers.Replace(capital, spelling) for capital, spelling in CAPITALS.items()),
        ]
    )
    tokenizer.decoder = decoders.Sequence(
        [
            decoders.Fuse(),
            *(decoders.Replace(spelling, capital) for capital, spelling in CAPITALS.items()),
        ]
    )
    tokenizer.add_special_tokens(["<unk>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return tmp_path
