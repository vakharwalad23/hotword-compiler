import re

from clips import LOOK_ALIKES, NEW_NAMES, TEST_NAMES, TUNING_NAMES, longer_list


def test_name_lists_do_not_overlap() -> None:
    lists = [set(longer_list(1000)), set(TUNING_NAMES), set(NEW_NAMES)]
    assert sum(map(len, lists)) == len(set.union(*lists))
    assert len(lists[0]) == 1000
    assert longer_list(20) == list(TEST_NAMES)
    assert len(NEW_NAMES) == 20


def test_look_alikes_contain_no_name() -> None:
    assert len(set(LOOK_ALIKES)) == 30
    names = {name.lower() for name in (*TEST_NAMES, *TUNING_NAMES, *NEW_NAMES)}
    words = {word for text in LOOK_ALIKES for word in re.findall(r"\w+", text.lower())}
    assert not names & words
