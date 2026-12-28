from pathlib import Path

import benchmark
import numpy as np
import onnx
import pytest
from benchmark import Bench, System
from earnings import CallClip, call_id

from hotword_compiler.decode import Decoder
from hotword_compiler.tokens import load_tokenizer
from hotword_compiler.trie import Boosts

LISTS = (("xyz", "a7"), ("abc",), ("xyz", "a7"))


@pytest.fixture
def bench(tiny_dir: Path, tiny_model: onnx.ModelProto, monkeypatch: pytest.MonkeyPatch) -> Bench:
    monkeypatch.setattr(benchmark, "DECODER", tiny_dir / "decoder_joint-model.onnx")
    rng = np.random.default_rng(0)
    clips = [
        CallClip(str(i), "call", names, "", rng.normal(size=(20 + i, 6)).astype(np.float32))
        for i, names in enumerate(LISTS)
    ]
    decoder = Decoder(tiny_model.SerializeToString())
    return Bench(decoder, load_tokenizer(tiny_dir / "tokenizer.json"), clips)


def test_every_way_of_decoding_agrees(bench: Bench) -> None:
    biases = bench.biases(System())
    tokens = bench.decode(biases)
    assert tokens == bench.decode_singly(biases) == bench.decode_compiled()


def test_each_clip_is_boosted_with_its_own_list(bench: Bench) -> None:
    first = bench.biases(System(Boosts(first=1.0)))[0]([])
    other = bench.biases(System(Boosts(first=1.0)))[1]([])
    merged = bench.biases(System(Boosts(first=1.0), merged=True))[0]([])
    assert (first + other).tolist() == merged.tolist()
    assert first.sum() == other.sum() == 1


def test_refused_names_are_left_out(bench: Bench) -> None:
    assert list(bench.pieces(("xyz", "a7"))) == ["xyz"]


def test_call_id_is_the_part_before_the_chunk() -> None:
    assert [call_id("4469291_chunk82"), call_id("4473238_chunk_50")] == ["4469291", "4473238"]
