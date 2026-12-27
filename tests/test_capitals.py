import pytest

from hotword_compiler.capitals import capitals_map, fix_capitals

CAPITALS = {"nosql": "NoSQL", "node.js": "Node.js", "tamil nadu": "Tamil Nadu"}


def test_map_goes_from_lower_case_to_the_right_spelling() -> None:
    assert capitals_map(["NoSQL", "redis"]) == ({"nosql": "NoSQL", "redis": "redis"}, [])


def test_names_that_differ_only_in_capitals_are_left_out() -> None:
    names = ["Mistral", "NoSQL", "MISTRAL"]
    assert capitals_map(names) == ({"nosql": "NoSQL"}, [["Mistral", "MISTRAL"]])


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ask noSQL now.", "Ask NoSQL now."),
        ('Is it "nosql"?', 'Is it "NoSQL"?'),
        ("NOSQL, noSQL's (nosql).", "NoSQL, NoSQL's (NoSQL)."),
        ("Use node.js.", "Use Node.js."),
        ("In tamil Nadu now.", "In Tamil Nadu now."),
        ("nosqlite mynosql nosql_x", "nosqlite mynosql nosql_x"),
        ("no SQL", "no SQL"),
        ("nodeXjs", "nodeXjs"),
    ],
    ids=[
        *("word", "quotes", "punctuation", "name-with-dot", "two-words"),
        *("only-contains-a-key", "split-name", "dot-is-literal"),
    ],
)
def test_fix_capitals(text: str, expected: str) -> None:
    assert fix_capitals(text, CAPITALS) == expected


def test_empty_map_changes_nothing() -> None:
    assert fix_capitals("Ask noSQL now.", {}) == "Ask noSQL now."
