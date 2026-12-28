"""Exactness on the real decoder."""

from pathlib import Path

import numpy as np
import onnx
import pytest

from hotword_compiler.decode import Decoder
from hotword_compiler.layouts import Layout, compile_model
from hotword_compiler.tokens import (
    HotwordError,
    load_tokenizer,
    lower_case_variants,
    words_to_pieces,
)
from hotword_compiler.trie import Boosts, Trie, reference_bonus
from hotword_compiler.verify import TOLERANCE, largest_difference, random_history

MODELS = Path(__file__).resolve().parent.parent / "models"
DECODER = MODELS / "decoder_joint-model.onnx"
SYLLABLES = ["bha", "dra", "gar", "jai", "kot", "lam", "nag", "pur", "shi", "tha", "vad", "zer"]
BOOSTS = Boosts(follow=8.0)

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not DECODER.exists(), reason="run scripts/download_models.py first"),
]


def made_up_trie(names: int, variants: bool) -> Trie:
    rng = np.random.default_rng(0)
    words: set[str] = set()
    while len(words) < names:
        words.add("".join(rng.choice(SYLLABLES, size=rng.integers(2, 5))).capitalize())
    tokenizer = load_tokenizer(MODELS / "tokenizer.json")
    pieces = words_to_pieces(tokenizer, sorted(words))
    extra = lower_case_variants(tokenizer, pieces) if variants else {}
    return Trie([*pieces.values(), *extra.values()])


def difference(layout: Layout, trie: Trie, compiled_boosts: Boosts = BOOSTS) -> float:
    original = Decoder(DECODER)
    compiled = compile_model(onnx.load(DECODER), trie, compiled_boosts, layout, 96)
    return largest_difference(
        original,
        Decoder(compiled.SerializeToString()),
        lambda history: reference_bonus(trie, history, BOOSTS, original.blank + 1),
        random_history(trie, original.blank, 1000),
    )


@pytest.mark.parametrize("variants", [True, False], ids=["variants", "no-variants"])
@pytest.mark.parametrize("names", [20, 200])
@pytest.mark.parametrize("layout", ["trie", "register"])
def test_scores_match_the_reference(layout: Layout, names: int, variants: bool) -> None:
    assert difference(layout, made_up_trie(names, variants)) < TOLERANCE


@pytest.mark.parametrize("layout", ["trie", "register"])
def test_checker_sees_a_wrong_boost(layout: Layout) -> None:
    worst = difference(layout, made_up_trie(20, True), Boosts(follow=7.5))
    assert worst == pytest.approx(0.5, abs=0.01)


def test_tokenizer_matches_the_exported_vocabulary() -> None:
    tokenizer = load_tokenizer(MODELS / "tokenizer.json")
    lines = (MODELS / "vocab.txt").read_text(encoding="utf-8").splitlines()
    exported = {int(i): piece for piece, i in (line.rsplit(" ", 1) for line in lines)}
    differing = [i for i in range(8192) if tokenizer.id_to_token(i) != exported[i]]
    assert differing == []


@pytest.mark.parametrize("word", ["DDR5", "Tele2 Russia", "GP500"])
def test_names_with_digits_are_accepted(word: str) -> None:
    assert list(words_to_pieces(load_tokenizer(MODELS / "tokenizer.json"), [word])) == [word]


@pytest.mark.parametrize(
    ("word", "reason"),
    [
        ("DDR5 \u4e2d", "no pieces"),
        ("Ab<|spk1|>", "no pieces"),
        ("5G smartphone", "spacing"),
        ("The Witcher 3", "spacing"),
    ],
    ids=["unknown-character", "control-token", "first-digit", "digit-after-space"],
)
def test_names_the_model_cannot_write_are_refused(word: str, reason: str) -> None:
    with pytest.raises(HotwordError, match=reason):
        words_to_pieces(load_tokenizer(MODELS / "tokenizer.json"), [word])
