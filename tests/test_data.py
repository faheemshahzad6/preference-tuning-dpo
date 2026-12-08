import pytest

from prefdpo.data import disjoint_slices, drop_prompts_seen, parse_transcript, prompt_key, render_plain, to_pair

CHOSEN = "\n\nHuman: How do I boil an egg?\n\nAssistant: Put it in boiling water for 9 minutes."
REJECTED = "\n\nHuman: How do I boil an egg?\n\nAssistant: I don't know."


def test_parse_transcript_roles_and_text():
    messages = parse_transcript(CHOSEN)
    assert messages == [
        {"role": "user", "content": "How do I boil an egg?"},
        {"role": "assistant", "content": "Put it in boiling water for 9 minutes."},
    ]


def test_parse_rejects_text_before_first_turn():
    with pytest.raises(ValueError):
        parse_transcript("hello\n\nHuman: hi")


def test_to_pair_shares_prompt():
    pair = to_pair(CHOSEN, REJECTED)
    assert pair["prompt"] == [{"role": "user", "content": "How do I boil an egg?"}]
    assert pair["chosen"].startswith("Put it")
    assert pair["rejected"] == "I don't know."


def test_to_pair_drops_identical_and_mismatched():
    assert to_pair(CHOSEN, CHOSEN) is None
    other = "\n\nHuman: Something else?\n\nAssistant: I don't know."
    assert to_pair(CHOSEN, other) is None


def test_to_pair_drops_empty_answer():
    assert to_pair(CHOSEN, "\n\nHuman: How do I boil an egg?\n\nAssistant: ") is None


def test_render_plain():
    pair = to_pair(CHOSEN, REJECTED)
    assert render_plain(pair["prompt"], "Yes.") == "Human: How do I boil an egg?\n\nAssistant: Yes."


def test_disjoint_slices_are_disjoint_and_repeatable():
    items = list(range(100))
    a, b, c = disjoint_slices(items, [10, 20, 30], seed=7)
    assert not (set(a) & set(b)) and not (set(b) & set(c)) and not (set(a) & set(c))
    assert (a, b, c) == tuple(disjoint_slices(items, [10, 20, 30], seed=7))
    with pytest.raises(ValueError):
        disjoint_slices(items, [60, 50], seed=7)


def test_drop_prompts_seen():
    pair = to_pair(CHOSEN, REJECTED)
    assert drop_prompts_seen([pair], {prompt_key(pair["prompt"])}) == []
    assert drop_prompts_seen([pair], set()) == [pair]
