import onnx
import pytest

from hotword_compiler.decode import Decoder
from hotword_compiler.layouts import Layout, compile_model
from hotword_compiler.trie import Boosts, Trie, reference_bonus
from hotword_compiler.verify import TOLERANCE, largest_difference, random_history

LAYOUTS: list[Layout] = ["trie"]
BLANK = 27
BOOSTS = Boosts(first=1.5)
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
    widened = compile_model(model, trie, compiled, layout)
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
def test_checker_sees_a_wrong_boost(tiny_model: onnx.ModelProto, layout: Layout) -> None:
    worst = difference(
        tiny_model, layout, [[1, 2, 3]], compiled=Boosts(follow=7.5), expected=Boosts(follow=8.0)
    )
    assert worst == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_only_widths_change(tiny_model: onnx.ModelProto, layout: Layout) -> None:
    compiled = compile_model(tiny_model, Trie([[1, 2, 3]]), Boosts(), layout)
    onnx.checker.check_model(compiled, full_check=True)
    for field in ("input", "output"):
        names = [[v.name for v in getattr(m.graph, field)] for m in (tiny_model, compiled)]
        assert names[0] == names[1]
    nodes = [[(n.op_type, n.input, n.output) for n in m.graph.node] for m in (tiny_model, compiled)]
    assert nodes[0] == nodes[1]
