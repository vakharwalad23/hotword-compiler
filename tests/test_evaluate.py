from pathlib import Path
from typing import cast

import numpy as np
import onnx
import pytest
from clips import Clip
from evaluate import Bench, Result, Setting, frames_early

from hotword_compiler.decode import Decoder, Encoder, Transcript
from hotword_compiler.tokens import load_tokenizer
from hotword_compiler.trie import Boosts

SETTING = Setting(variants=False, boosts=Boosts(first=20.0, follow=30.0, blank=3.0))
FRAMES = np.random.default_rng(0).normal(size=(20, 6)).astype(np.float32)


@pytest.fixture
def bench(tiny_dir: Path, tiny_model: onnx.ModelProto) -> Bench:
    tokenizer = load_tokenizer(tiny_dir / "tokenizer.json")
    decoder = Decoder(tiny_model.SerializeToString())
    return Bench(cast(Encoder, None), tokenizer, decoder, tiny_model)


def test_compiled_models_agree_with_the_loop(bench: Bench) -> None:
    result = bench.checked(["xyz"], SETTING, [Clip(FRAMES, "xyz")])
    assert result.tokens != bench.original([Clip(FRAMES, "xyz")]).tokens
    assert (bench.disagreements, bench.compared) == (0, 2)


def test_a_wrong_compiled_model_is_counted(bench: Bench, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "compiled", lambda *_: bench.model.SerializeToString())
    bench.checked(["xyz"], SETTING, [Clip(FRAMES, "xyz")])
    assert (bench.disagreements, bench.compared) == (2, 2)


def test_an_earlier_name_counts_as_positive(bench: Bench) -> None:
    before, after = (
        Result([Transcript([1, 2, 3], frames, 3)], ["abc"], 0.0)
        for frames in ([1, 3, 9], [1, 2, 4])
    )
    assert frames_early(bench, ["abc"], [Clip(FRAMES, "abc")], before, after) == [5]
