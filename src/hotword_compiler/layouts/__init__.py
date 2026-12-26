"""Compile a trie into a model."""

from typing import Literal

import onnx

from hotword_compiler.graph import read_weights, write_weights
from hotword_compiler.layouts import trie
from hotword_compiler.trie import Boosts, Trie

Layout = Literal["trie"]


def compile_model(
    model: onnx.ModelProto, hotwords: Trie, boosts: Boosts, layout: Layout
) -> onnx.ModelProto:
    """Return a copy of the model that adds the hotword bonus to its scores."""
    return write_weights(model, trie.widen(read_weights(model), hotwords, boosts), layout)
