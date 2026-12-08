"""Stage 2: baselines measured before any training: chance, the length rule, and the untuned model's margins."""

import time

from prefdpo import config, policy
from prefdpo.data import read_jsonl
from prefdpo.metrics import bootstrap_ci, mean, pair_outcomes, pairwise_accuracy
from prefdpo.runtime import MemoryWatch, device, machine, seed_everything, write_json


def length_rule(pairs: list[dict]) -> dict:
    """Always prefer the longer answer, by characters."""
    c = [len(p["chosen"]) for p in pairs]
    r = [len(p["rejected"]) for p in pairs]
    return {
        "accuracy": pairwise_accuracy(c, r),
        "ci95": bootstrap_ci(pair_outcomes(c, r), config.SEED),
        "pairs": len(pairs),
    }


def margins(model, tok, pairs: list[dict], dev) -> list[float]:
    chosen = policy.answer_logprobs(model, tok, [(p["prompt"], p["chosen"]) for p in pairs], dev)
    rejected = policy.answer_logprobs(model, tok, [(p["prompt"], p["rejected"]) for p in pairs], dev)
    return [round(c - r, 4) for c, r in zip(chosen, rejected, strict=True)]


def summarise(m: list[float]) -> dict:
    return {
        "pairs": len(m),
        "mean_margin_nats": mean(m),
        "mean_margin_ci95": bootstrap_ci(m, config.SEED),
        "share_chosen_more_likely": sum(1 for x in m if x > 0) / len(m),
        "per_pair": m,
    }


def main() -> None:
    seed_everything(config.SEED)
    dev, data, watch = device(), config.data_dir(), MemoryWatch()
    rm_test, rm_val = read_jsonl(data / "rm_test.jsonl"), read_jsonl(data / "rm_val.jsonl")
    margin_eval, dpo_val = read_jsonl(data / "dpo_margin_eval.jsonl"), read_jsonl(data / "dpo_val.jsonl")

    start = time.perf_counter()
    tok, model = policy.load_tokenizer(), policy.load_model().to(dev)
    test_m, val_m = margins(model, tok, margin_eval, dev), margins(model, tok, dpo_val, dev)
    watch.sample()
    write_json(
        config.results_dir() / "baselines.json",
        {
            "reward_task": {
                "chance_accuracy": 0.5,
                "length_rule_test": length_rule(rm_test),
                "length_rule_val": length_rule(rm_val),
            },
            "policy_before": {
                "model": config.POLICY_ID,
                "test": summarise(test_m),
                "dpo_val": summarise(val_m),
            },
            "seconds": round(time.perf_counter() - start, 1),
            "memory": watch.report(),
            "machine": machine(),
        },
    )
    print(f"length rule {length_rule(rm_test)['accuracy']:.3f}; base margin {mean(test_m):.3f}")


if __name__ == "__main__":
    main()
