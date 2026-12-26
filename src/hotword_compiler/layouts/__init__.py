"""Choose a layout and compile a trie into a model."""

from typing import Literal

import onnx

from hotword_compiler.graph import read_weights, write_weights
from hotword_compiler.layouts import register, trie
from hotword_compiler.trie import Boosts, Trie

Layout = Literal["trie", "register"]


def default_code_size(names: int) -> int:
    """Return a code size that is wide enough for a list of this length."""
    return 96 if names <= 200 else 128


def smaller_layout(hotwords: Trie, code_size: int) -> Layout:
    """Pick the layout that adds fewer LSTM units."""
    wide = trie.extra_units(hotwords) > register.extra_units(hotwords, code_size)
    return "register" if wide else "trie"


def compile_model(
    model: onnx.ModelProto, hotwords: Trie, boosts: Boosts, layout: Layout, code_size: int
) -> onnx.ModelProto:
    """Return a copy of the model that adds the hotword bonus to its scores."""
    base = read_weights(model)
    if layout == "trie":
        widened = trie.widen(base, hotwords, boosts)
    else:
        widened = register.widen(base, hotwords, boosts, code_size)
    return write_weights(model, widened, layout)
