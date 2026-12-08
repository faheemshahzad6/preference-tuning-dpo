"""Stage 6: write the README tables from results/*.json, so the README cannot drift from the results."""

import re

from prefdpo import config
from prefdpo.data import read_jsonl
from prefdpo.runtime import read_json

START, END = "<!-- results:start -->", "<!-- results:end -->"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def ci_pct(ci) -> str:
    return f"{100 * ci[0]:.1f}% to {100 * ci[1]:.1f}%"


def nats(x: float) -> str:
    return f"{x:+.2f} nats"


def build() -> str:
    res = config.results_dir()
    data, base, rm = (
        read_json(res / "data.json"),
        read_json(res / "baselines.json"),
        read_json(res / "reward_model.json"),
    )
    dpo, ev = read_json(res / "dpo_train.json"), read_json(res / "evaluation.json")
    sizes = data["split_sizes_pairs"]
    length = base["reward_task"]["length_rule_test"]
    m, judge, lengths = ev["margins_test"], ev["reward_model_judge"], ev["answer_length_chars"]
    gens = read_jsonl(res / "generations.jsonl")
    longer_wins = sum(
        (len(g["tuned_answer"]) > len(g["base_answer"])) == (g["tuned_score"] > g["base_score"])
        for g in gens
        if len(g["tuned_answer"]) != len(g["base_answer"]) and g["tuned_score"] != g["base_score"]
    ) / sum(1 for g in gens if len(g["tuned_answer"]) != len(g["base_answer"]) and g["tuned_score"] != g["base_score"])

    lines = [
        "**Part 1: reward model.** Accuracy at picking the human-preferred answer on "
        f"{rm['test_pairs']:,} held-out test pairs (95% bootstrap interval in brackets).",
        "",
        "| Method | Accuracy on held-out pairs |",
        "|---|---|",
        "| Chance | 50.0% |",
        f"| Always prefer the longer answer | {pct(length['accuracy'])} ({ci_pct(length['ci95'])}) |",
        f"| Reward model, {rm['train_pairs']:,} training pairs | {pct(rm['test_accuracy'])} "
        f"({ci_pct(rm['test_accuracy_ci95'])}) |",
        "",
        "**Part 2: DPO.** The untuned and the DPO-tuned model on held-out test data. The margin is the "
        "log-probability the model gives the human-preferred reference answer minus the rejected one, "
        f"averaged over {m['pairs']} test pairs.",
        "",
        "| Measure | Untuned model | DPO-tuned model |",
        "|---|---|---|",
        f"| Mean preference margin | {nats(m['mean_margin_before_nats'])} | {nats(m['mean_margin_after_nats'])} |",
        f"| Pairs where the preferred answer is more likely | {pct(m['share_chosen_more_likely_before'])} "
        f"| {pct(m['share_chosen_more_likely_after'])} |",
        f"| Mean reward-model score of its own answers ({judge['n']} prompts) | {judge['mean_score_base']:.2f} "
        f"| {judge['mean_score_tuned']:.2f} |",
        f"| Mean answer length | {lengths['mean_base']:.0f} characters | {lengths['mean_tuned']:.0f} characters |",
        "",
        f"Change in margin: {nats(m['mean_change_nats'])} (95% interval {m['mean_change_ci95'][0]:+.2f} to "
        f"{m['mean_change_ci95'][1]:+.2f} nats); the margin grew on {pct(m['share_pairs_margin_increased'])} of "
        "the pairs.",
        "",
        f"Reward-model win rate of the tuned model over the untuned one: {pct(judge['win_rate'])} "
        f"({judge['wins']} wins, {judge['ties']} ties, {judge['losses']} losses, over {judge['n']} prompts; "
        f"95% interval {ci_pct(judge['win_rate_ci95'])}). The tuned answer is longer on "
        f"{pct(lengths['share_tuned_longer'])} of prompts, and the reward model picks the longer of the two answers "
        f"on {pct(longer_wins)} of the prompts where the two answers differ in length and score.",
        "",
        "**Split sizes (pairs).** "
        f"Reward model: {sizes['rm_train']:,} train, {sizes['rm_val']} validation, {sizes['rm_test']:,} test. "
        f"DPO: {sizes['dpo_train']} train, {sizes['dpo_val']} validation, {sizes['dpo_margin_eval']} test pairs "
        f"for the margin, {sizes['gen_prompts']} test prompts for generation.",
        "",
        "**Wall-clock time on the machine below (GPU shared with other jobs).** "
        f"Data {data['seconds']:.0f} s; baselines {base['seconds']:.0f} s; reward model training "
        f"{rm['timings']['train_seconds'] / 60:.1f} min; DPO training {dpo['train_seconds'] / 60:.1f} min "
        f"({dpo['optimizer_steps']} optimizer steps); evaluation "
        f"{sum(ev['timings'].values()) / 60:.1f} min. Peak GPU memory as sampled: reward model "
        f"{rm['memory']['peak_mps_driver_gb']:.1f} GB, DPO {dpo['memory']['peak_mps_driver_gb']:.1f} GB, "
        f"evaluation {ev['memory']['peak_mps_driver_gb']:.1f} GB. Machine: {rm['machine']['chip']}, "
        f"PyTorch {rm['machine']['torch']} on {rm['machine']['device']}.",
    ]
    return "\n".join(lines)


def main() -> None:
    block = f"{START}\n{build()}\n{END}"
    if config.is_smoke():
        # The smoke run never touches the real README.
        (config.run_dir() / "results_block.md").write_text(block + "\n")
        print(block)
        return
    readme = config.ROOT / "README.md"
    text = readme.read_text()
    new, count = re.subn(re.escape(START) + r".*?" + re.escape(END), lambda _: block, text, flags=re.S)
    if count != 1:
        raise SystemExit("README.md needs exactly one results block")
    readme.write_text(new)
    print(block)


if __name__ == "__main__":
    main()
