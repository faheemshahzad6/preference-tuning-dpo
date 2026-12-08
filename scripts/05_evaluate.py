"""Stage 5: compare the untuned and DPO-tuned model on held-out prompts and pairs."""

import gc
import time

import torch

from prefdpo import config, policy, reward
from prefdpo.data import read_jsonl, render_plain, write_jsonl
from prefdpo.metrics import bootstrap_ci, mean, win_rate
from prefdpo.runtime import MemoryWatch, device, machine, read_json, seed_everything, write_json

SAMPLES = 20


def margins(model, tok, pairs, dev) -> list[float]:
    chosen = policy.answer_logprobs(model, tok, [(p["prompt"], p["chosen"]) for p in pairs], dev)
    rejected = policy.answer_logprobs(model, tok, [(p["prompt"], p["rejected"]) for p in pairs], dev)
    return [round(c - r, 4) for c, r in zip(chosen, rejected, strict=True)]


def free(model) -> None:
    del model
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def compare_margins(before: list[float], after: list[float]) -> dict:
    delta = [a - b for a, b in zip(after, before, strict=True)]
    return {
        "pairs": len(before),
        "mean_margin_before_nats": mean(before),
        "mean_margin_after_nats": mean(after),
        "mean_change_nats": mean(delta),
        "mean_change_ci95": bootstrap_ci(delta, config.SEED),
        "share_chosen_more_likely_before": sum(1 for x in before if x > 0) / len(before),
        "share_chosen_more_likely_after": sum(1 for x in after if x > 0) / len(after),
        "share_pairs_margin_increased": sum(1 for x in delta if x > 0) / len(delta),
    }


def side_by_side(rows: list[dict]) -> str:
    lines = [
        "# Side-by-side samples",
        "",
        "The first 20 held-out prompts, in a fixed order. Both models decode greedily with the same settings.",
        "Reward scores come from the reward model trained in this repository; higher means it predicts people",
        "would prefer that answer. The prompts are from Anthropic hh-rlhf (helpful-base, test split).",
        "",
    ]
    for row in rows:
        lines.append(f"## Prompt {row['id']}")
        lines.append("")
        for message in row["prompt"]:
            speaker = "Human" if message["role"] == "user" else "Assistant"
            lines.append(f"**{speaker}:** {message['content']}")
            lines.append("")
        lines.append(f"### Untuned model (reward score {row['base_score']:.2f})")
        lines.append("")
        lines.append(row["base_answer"] or "(empty)")
        lines.append("")
        lines.append(f"### DPO-tuned model (reward score {row['tuned_score']:.2f})")
        lines.append("")
        lines.append(row["tuned_answer"] or "(empty)")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    seed_everything(config.SEED)
    dev, data, watch, timings = device(), config.data_dir(), MemoryWatch(), {}
    margin_eval, dpo_val = read_jsonl(data / "dpo_margin_eval.jsonl"), read_jsonl(data / "dpo_val.jsonl")
    prompts = read_jsonl(data / "gen_prompts.jsonl")
    before = read_json(config.results_dir() / "baselines.json")["policy_before"]
    tok = policy.load_tokenizer()

    start = time.perf_counter()
    base = policy.load_model().to(dev)
    base_answers = policy.generate(base, tok, [p["prompt"] for p in prompts], dev)
    watch.sample()
    free(base)
    timings["generate_base_seconds"] = round(time.perf_counter() - start, 1)

    start = time.perf_counter()
    tuned = policy.load_model(config.adapter_dir()).to(dev)
    test_after, val_after = margins(tuned, tok, margin_eval, dev), margins(tuned, tok, dpo_val, dev)
    timings["margins_tuned_seconds"] = round(time.perf_counter() - start, 1)
    start = time.perf_counter()
    tuned_answers = policy.generate(tuned, tok, [p["prompt"] for p in prompts], dev)
    watch.sample()
    free(tuned)
    timings["generate_tuned_seconds"] = round(time.perf_counter() - start, 1)

    start = time.perf_counter()
    rm_dir = config.checkpoints_dir() / "reward-model"
    rm_tok, rm = reward.load_tokenizer(str(rm_dir), None), reward.load_model(str(rm_dir), None).to(dev)
    base_scores = reward.score(
        rm, rm_tok, [render_plain(p["prompt"], a) for p, a in zip(prompts, base_answers, strict=True)], dev
    )
    tuned_scores = reward.score(
        rm, rm_tok, [render_plain(p["prompt"], a) for p, a in zip(prompts, tuned_answers, strict=True)], dev
    )
    timings["reward_scoring_seconds"] = round(time.perf_counter() - start, 1)
    watch.sample()

    rows = [
        {
            "id": p["id"],
            "prompt": p["prompt"],
            "base_answer": b,
            "tuned_answer": t,
            "base_score": round(bs, 4),
            "tuned_score": round(ts, 4),
        }
        for p, b, t, bs, ts in zip(prompts, base_answers, tuned_answers, base_scores, tuned_scores, strict=True)
    ]
    write_jsonl(config.results_dir() / "generations.jsonl", rows)
    samples_dir = config.run_dir() / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    (samples_dir / "side_by_side.md").write_text(side_by_side(rows[:SAMPLES]))

    base_len = [len(a) for a in base_answers]
    tuned_len = [len(a) for a in tuned_answers]
    wr = win_rate(tuned_scores, base_scores)
    outcomes = [1.0 if t > b else 0.5 if t == b else 0.0 for t, b in zip(tuned_scores, base_scores, strict=True)]
    write_json(
        config.results_dir() / "evaluation.json",
        {
            "margins_test": compare_margins(before["test"]["per_pair"], test_after),
            "margins_dpo_val": compare_margins(before["dpo_val"]["per_pair"], val_after),
            "reward_model_judge": {
                **wr,
                "win_rate_ci95": bootstrap_ci(outcomes, config.SEED),
                "mean_score_base": mean(base_scores),
                "mean_score_tuned": mean(tuned_scores),
                "identical_answers": sum(1 for b, t in zip(base_answers, tuned_answers, strict=True) if b == t),
            },
            "answer_length_chars": {
                "mean_base": mean(base_len),
                "mean_tuned": mean(tuned_len),
                "share_tuned_longer": sum(1 for b, t in zip(base_len, tuned_len, strict=True) if t > b) / len(base_len),
            },
            "generation": {
                "prompts": len(prompts),
                "decoding": "greedy, repetition_penalty 1.1 (the model's default), max 192 new tokens",
            },
            "per_pair_margins_after_test": test_after,
            "timings": timings,
            "memory": watch.report(),
            "machine": machine(),
        },
    )
    print(f"win rate {wr['win_rate']:.3f}; margin {mean(before['test']['per_pair']):.3f} -> {mean(test_after):.3f}")


if __name__ == "__main__":
    main()
