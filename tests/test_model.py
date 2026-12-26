"""Exactness on the real decoder."""

from pathlib import Path

import numpy as np
import onnx
import pytest

from hotword_compiler.decode import Decoder
from hotword_compiler.layouts import Layout, compile_model
from hotword_compiler.tokens import load_tokenizer, words_to_pieces
from hotword_compiler.trie import Boosts, Trie, reference_bonus
from hotword_compiler.verify import TOLERANCE, largest_difference, random_history

MODELS = Path(__file__).resolve().parent.parent / "models"
DECODER = MODELS / "decoder_joint-model.onnx"
SYLLABLES = ["bha", "dra", "gar", "jai", "kot", "lam", "nag", "pur", "shi", "tha", "vad", "zer"]

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not DECODER.exists(), reason="run scripts/download_models.py first"),
]


def made_up_trie(names: int) -> Trie:
    rng = np.random.default_rng(0)
    words: set[str] = set()
    while len(words) < names:
        words.add("".join(rng.choice(SYLLABLES, size=rng.integers(2, 5))).capitalize())
    pieces = words_to_pieces(load_tokenizer(MODELS / "tokenizer.json"), sorted(words))
    return Trie(pieces.values())


def difference(layout: Layout, names: int, boost: float) -> float:
    trie = made_up_trie(names)
    original = Decoder(DECODER)
    compiled = compile_model(onnx.load(DECODER), trie, Boosts(follow=boost), layout, 96)
    return largest_difference(
        original,
        Decoder(compiled.SerializeToString()),
        lambda history: reference_bonus(trie, history, Boosts(), original.blank + 1),
        random_history(trie, original.blank, 1000),
    )


@pytest.mark.parametrize("names", [20, 200])
@pytest.mark.parametrize("layout", ["trie", "register"])
def test_scores_match_the_reference(layout: Layout, names: int) -> None:
    assert difference(layout, names, boost=8.0) < TOLERANCE


@pytest.mark.parametrize("layout", ["trie", "register"])
def test_checker_sees_a_wrong_boost(layout: Layout) -> None:
    assert difference(layout, 20, boost=7.5) == pytest.approx(0.5, abs=0.01)


def test_tokenizer_matches_the_exported_vocabulary() -> None:
    tokenizer = load_tokenizer(MODELS / "tokenizer.json")
    lines = (MODELS / "vocab.txt").read_text(encoding="utf-8").splitlines()
    exported = {int(i): piece for piece, i in (line.rsplit(" ", 1) for line in lines)}
    differing = [i for i in range(8192) if tokenizer.id_to_token(i) != exported[i]]
    assert differing == []
