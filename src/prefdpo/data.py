"""Turn hh-rlhf transcripts into (prompt messages, chosen answer, rejected answer) pairs."""

import json
import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

_TURN = re.compile(r"\n\n(Human|Assistant): ")


def parse_transcript(text: str) -> list[dict]:
    """Split a '\\n\\nHuman: ...\\n\\nAssistant: ...' transcript into chat messages."""
    parts = _TURN.split(text)
    if parts[0].strip():
        raise ValueError("transcript does not start with a Human or Assistant turn")
    messages = []
    for speaker, content in zip(parts[1::2], parts[2::2], strict=True):
        role = "user" if speaker == "Human" else "assistant"
        messages.append({"role": role, "content": content.strip()})
    return messages


def to_pair(chosen_text: str, rejected_text: str) -> dict | None:
    """Build one pair, or None when the two transcripts do not share a prompt or the answers are unusable."""
    try:
        chosen = parse_transcript(chosen_text)
        rejected = parse_transcript(rejected_text)
    except ValueError:
        return None
    if not chosen or not rejected or chosen[-1]["role"] != "assistant" or rejected[-1]["role"] != "assistant":
        return None
    prompt = chosen[:-1]
    if prompt != rejected[:-1] or not prompt or prompt[-1]["role"] != "user":
        return None
    # Roles must alternate, starting with the user, for the chat template.
    for i, message in enumerate(prompt):
        if message["role"] != ("user" if i % 2 == 0 else "assistant") or not message["content"]:
            return None
    a, b = chosen[-1]["content"], rejected[-1]["content"]
    if not a or not b or a == b:
        return None
    return {"prompt": prompt, "chosen": a, "rejected": b}


def render_plain(prompt: Sequence[dict], answer: str) -> str:
    """Plain 'Human:/Assistant:' text, the form the reward model reads."""
    lines = []
    for message in prompt:
        speaker = "Human" if message["role"] == "user" else "Assistant"
        lines.append(f"{speaker}: {message['content']}")
    lines.append(f"Assistant: {answer}")
    return "\n\n".join(lines)


def prompt_key(prompt: Sequence[dict]) -> str:
    return json.dumps(list(prompt), sort_keys=True)


def disjoint_slices(items: Sequence, sizes: Sequence[int], seed: int) -> list[list]:
    """Shuffle once with a fixed seed and cut consecutive, non-overlapping slices."""
    if sum(sizes) > len(items):
        raise ValueError(f"asked for {sum(sizes)} items but only {len(items)} are available")
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    out, start = [], 0
    for size in sizes:
        out.append([items[i] for i in order[start : start + size]])
        start += size
    return out


def drop_prompts_seen(pairs: Iterable[dict], seen: set[str]) -> list[dict]:
    """Remove test pairs whose exact prompt also appears in training data."""
    return [p for p in pairs if prompt_key(p["prompt"]) not in seen]


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]
