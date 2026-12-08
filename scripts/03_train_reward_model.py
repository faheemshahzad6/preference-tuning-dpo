"""Stage 3: train the pairwise reward model, then score the held-out test pairs once."""

import math
import random
import time

import torch
from transformers import get_linear_schedule_with_warmup

from prefdpo import config, reward
from prefdpo.data import read_jsonl, render_plain
from prefdpo.metrics import bootstrap_ci, pair_outcomes, pairwise_accuracy
from prefdpo.runtime import MemoryWatch, device, machine, seed_everything, write_json

BATCH_PAIRS = 8
LEARNING_RATE = 3e-5
EPOCHS = 1
WARMUP_SHARE = 0.05


def texts(pairs: list[dict]) -> tuple[list[str], list[str]]:
    return (
        [render_plain(p["prompt"], p["chosen"]) for p in pairs],
        [render_plain(p["prompt"], p["rejected"]) for p in pairs],
    )


def evaluate(model, tok, pairs, dev) -> tuple[float, list[float], list[float]]:
    chosen, rejected = texts(pairs)
    c, r = reward.score(model, tok, chosen, dev), reward.score(model, tok, rejected, dev)
    return pairwise_accuracy(c, r), c, r


def main() -> None:
    seed_everything(config.SEED)
    dev = device()
    data = config.data_dir()
    train, val, test = (read_jsonl(data / f"{n}.jsonl") for n in ("rm_train", "rm_val", "rm_test"))
    tok, model = reward.load_tokenizer(), reward.load_model().to(dev)
    watch, timings, log = MemoryWatch(), {}, []

    val_before, _, _ = evaluate(model, tok, val, dev)
    steps = EPOCHS * math.ceil(len(train) / BATCH_PAIRS)
    optim = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(optim, int(WARMUP_SHARE * steps), steps)
    rng = random.Random(config.SEED)

    start = time.perf_counter()
    step = 0
    for _ in range(EPOCHS):
        order = list(range(len(train)))
        rng.shuffle(order)
        for i in range(0, len(order), BATCH_PAIRS):
            batch = [train[j] for j in order[i : i + BATCH_PAIRS]]
            chosen, rejected = texts(batch)
            model.train()
            # Chosen and rejected go through in one forward pass so they share padding and dropout state.
            logits = model(**reward.encode(tok, chosen + rejected, dev)).logits.squeeze(-1)
            loss = reward.pairwise_loss(logits[: len(batch)], logits[len(batch) :])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0 or step == steps:
                watch.sample()
                # Varying batch shapes fragment the MPS cache; without this the run hit the 16 GB cap at step 425.
                torch.mps.empty_cache()
                log.append({"step": step, "loss": round(loss.item(), 4)})
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.perf_counter() - start:.0f}s", flush=True)
    timings["train_seconds"] = round(time.perf_counter() - start, 1)

    val_after, _, _ = evaluate(model, tok, val, dev)
    start = time.perf_counter()
    test_acc, c, r = evaluate(model, tok, test, dev)
    timings["test_scoring_seconds"] = round(time.perf_counter() - start, 1)
    watch.sample()

    out_dir = config.checkpoints_dir() / "reward-model"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    write_json(
        config.results_dir() / "reward_model.json",
        {
            "base_model": config.REWARD_BASE_ID,
            "base_revision": config.REWARD_BASE_REVISION,
            "train_pairs": len(train),
            "val_pairs": len(val),
            "test_pairs": len(test),
            "hyperparameters": {
                "batch_pairs": BATCH_PAIRS,
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "warmup_share": WARMUP_SHARE,
                "max_tokens": config.RM_MAX_TOKENS,
                "truncation": "left (keeps the answer)",
                "precision": "float32",
                "seed": config.SEED,
            },
            "val_accuracy_before_training": val_before,
            "val_accuracy_after_training": val_after,
            "test_accuracy": test_acc,
            "test_accuracy_ci95": bootstrap_ci(pair_outcomes(c, r), config.SEED),
            "loss_log": log,
            "timings": timings,
            "memory": watch.report(),
            "machine": machine(),
        },
    )
    print(f"val {val_before:.3f} -> {val_after:.3f}, test {test_acc:.3f}")


if __name__ == "__main__":
    main()
