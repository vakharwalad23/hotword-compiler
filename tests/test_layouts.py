import onnx
import pytest

from hotword_compiler.decode import Decoder
from hotword_compiler.layouts import Layout, compile_model, default_code_size, smaller_layout
from hotword_compiler.layouts.register import piece_codes
from hotword_compiler.trie import Boosts, Trie, reference_bonus
from hotword_compiler.verify import TOLERANCE, largest_difference, random_history

LAYOUTS: list[Layout] = ["trie", "register"]
BLANK = 27
BOOSTS = Boosts(first=1.5, blank=3.0)
HOTWORDS = {
    "shared-first-piece": [[1, 2, 3], [1, 4, 5]],
    "name-is-prefix": [[1, 2], [1, 2, 3, 4]],
    "repeated-piece": [[1, 1, 2], [3, 3, 3, 3]],
    "single-piece": [[5], [6, 7]],
    "only-single-piece": [[5]],
    "overlapping-names": [[1, 2, 3, 4], [2, 3, 5], [3, 6]],
}


def difference(
    model: onnx.ModelProto,
    layout: Layout,
    hotwords: list[list[int]],
    history: list[int] | None = None,
    compiled: Boosts = BOOSTS,
    expected: Boosts = BOOSTS,
) -> float:
    trie = Trie(hotwords)
    widened = compile_model(model, trie, compiled, layout, code_size=96)
    return largest_difference(
        Decoder(model.SerializeToString()),
        Decoder(widened.SerializeToString()),
        lambda tokens: reference_bonus(trie, tokens, expected, BLANK + 1),
        random_history(trie, BLANK, 300) if history is None else history,
    )


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("hotwords", HOTWORDS.values(), ids=HOTWORDS.keys())
def test_scores_match_the_reference(
    tiny_model: onnx.ModelProto, layout: Layout, hotwords: list[list[int]]
) -> None:
    assert difference(tiny_model, layout, hotwords) < TOLERANCE


@pytest.mark.parametrize("layout", LAYOUTS)
def test_blank_between_pieces_breaks_the_match(tiny_model: onnx.ModelProto, layout: Layout) -> None:
    history = [1, BLANK, 2, 1, 2, BLANK, BLANK, 3, 1, 2, 3]
    assert difference(tiny_model, layout, [[1, 2, 3]], history) < TOLERANCE


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "wrong", [Boosts(follow=7.5, blank=3.0), Boosts(follow=8.0, blank=2.5)], ids=["main", "blank"]
)
def test_checker_sees_a_wrong_boost(
    tiny_model: onnx.ModelProto, layout: Layout, wrong: Boosts
) -> None:
    expected = Boosts(follow=8.0, blank=3.0)
    worst = difference(tiny_model, layout, [[1, 2, 3]], compiled=wrong, expected=expected)
    assert worst == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_widths_change(tiny_model: onnx.ModelProto, layout: Layout) -> None:
    compiled = compile_model(tiny_model, Trie([[1, 2, 3]]), Boosts(), layout, 96)
    onnx.checker.check_model(compiled, full_check=True)
    for field in ("input", "output"):
        names = [[v.name for v in getattr(m.graph, field)] for m in (tiny_model, compiled)]
        assert names[0] == names[1]
    nodes = [[(n.op_type, n.input, n.output) for n in m.graph.node] for m in (tiny_model, compiled)]
    assert nodes[0] == nodes[1]


def test_short_codes_are_rejected() -> None:
    with pytest.raises(ValueError, match="raise the code size"):
        piece_codes([1, 2], BLANK + 1, 4)


def test_auto_picks_the_smaller_lstm() -> None:
    assert smaller_layout(Trie([[1, 2, 3]]), 96) == "trie"
    pairs = [[a, b] for a in range(1, 12) for b in range(12, 27)]
    assert smaller_layout(Trie(pairs), 96) == "register"
    assert (default_code_size(200), default_code_size(1000)) == (96, 128)
