"""Stage 1: download hh-rlhf (helpful-base), parse it into pairs and cut fixed, disjoint splits."""

import time

from datasets import load_dataset
from transformers import AutoTokenizer

from prefdpo import config
from prefdpo.data import disjoint_slices, drop_prompts_seen, prompt_key, to_pair, write_jsonl
from prefdpo.runtime import write_json


def parse_split(rows) -> tuple[list[dict], int]:
    pairs, dropped = [], 0
    for row in rows:
        pair = to_pair(row["chosen"], row["rejected"])
        if pair is None:
            dropped += 1
        else:
            pairs.append(pair)
    return pairs, dropped


def fits_policy(pair: dict, tokenizer) -> bool:
    prompt_ids = tokenizer.apply_chat_template(pair["prompt"], add_generation_prompt=True, tokenize=True)
    if hasattr(prompt_ids, "input_ids"):
        prompt_ids = prompt_ids["input_ids"]
    if len(prompt_ids) > config.DPO_MAX_PROMPT_TOKENS:
        return False
    longest = max(len(tokenizer(pair[k])["input_ids"]) for k in ("chosen", "rejected"))
    return len(prompt_ids) + longest + 1 <= config.DPO_MAX_TOTAL_TOKENS


def main() -> None:
    start = time.perf_counter()
    sizes = config.sizes()
    ds = load_dataset(config.DATASET_ID, data_dir=config.DATASET_DIR, revision=config.DATASET_REVISION)
    tok = AutoTokenizer.from_pretrained(config.POLICY_ID, revision=config.POLICY_REVISION)

    train_pairs, train_dropped = parse_split(ds["train"])
    test_pairs, test_dropped = parse_split(ds["test"])

    rm_train, rm_val, rest = disjoint_slices(
        train_pairs, [sizes.rm_train, sizes.rm_val, len(train_pairs) - sizes.rm_train - sizes.rm_val], config.SEED
    )
    fitting = []
    for pair in rest:
        if len(fitting) == sizes.dpo_train + sizes.dpo_val:
            break
        if fits_policy(pair, tok):
            fitting.append(pair)
    dpo_train, dpo_val = fitting[: sizes.dpo_train], fitting[sizes.dpo_train :]

    seen = {prompt_key(p["prompt"]) for p in train_pairs}
    test_clean = drop_prompts_seen(test_pairs, seen)
    (test_shuffled,) = disjoint_slices(test_clean, [len(test_clean)], config.SEED)
    rm_test = test_shuffled if sizes.rm_test is None else test_shuffled[: sizes.rm_test]

    margin_eval = [p for p in rm_test if fits_policy(p, tok)][: sizes.dpo_margin_eval]
    gen_prompts, used = [], set()
    for pair in margin_eval:
        key = prompt_key(pair["prompt"])
        if key not in used and len(gen_prompts) < sizes.gen_prompts:
            used.add(key)
            gen_prompts.append({"id": len(gen_prompts), **pair})

    out = config.data_dir()
    counts = {
        "rm_train": write_jsonl(out / "rm_train.jsonl", rm_train),
        "rm_val": write_jsonl(out / "rm_val.jsonl", rm_val),
        "dpo_train": write_jsonl(out / "dpo_train.jsonl", dpo_train),
        "dpo_val": write_jsonl(out / "dpo_val.jsonl", dpo_val),
        "rm_test": write_jsonl(out / "rm_test.jsonl", rm_test),
        "dpo_margin_eval": write_jsonl(out / "dpo_margin_eval.jsonl", margin_eval),
        "gen_prompts": write_jsonl(out / "gen_prompts.jsonl", gen_prompts),
    }
    write_json(
        config.results_dir() / "data.json",
        {
            "dataset": f"{config.DATASET_ID}/{config.DATASET_DIR}",
            "revision": config.DATASET_REVISION,
            "seed": config.SEED,
            "official_train_rows": len(ds["train"]),
            "official_test_rows": len(ds["test"]),
            "train_rows_dropped_unparseable_or_identical": train_dropped,
            "test_rows_dropped_unparseable_or_identical": test_dropped,
            "test_pairs_dropped_prompt_also_in_train": len(test_pairs) - len(test_clean),
            "split_sizes_pairs": counts,
            "dpo_token_limits": {
                "max_prompt_tokens": config.DPO_MAX_PROMPT_TOKENS,
                "max_total_tokens": config.DPO_MAX_TOTAL_TOKENS,
            },
            "dpo_train_answer_chars": {
                "mean_chosen": sum(len(p["chosen"]) for p in dpo_train) / len(dpo_train),
                "mean_rejected": sum(len(p["rejected"]) for p in dpo_train) / len(dpo_train),
                "share_chosen_longer": sum(len(p["chosen"]) > len(p["rejected"]) for p in dpo_train) / len(dpo_train),
            },
            "seconds": round(time.perf_counter() - start, 1),
        },
    )
    print(counts)


if __name__ == "__main__":
    main()
