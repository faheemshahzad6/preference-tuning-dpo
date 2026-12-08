"""Stage 4: tune the small chat model with DPO (TRL DPOTrainer, LoRA adapter) on the DPO training pairs."""

import os
import shutil
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
from trl import DPOConfig, DPOTrainer

from prefdpo import config, policy
from prefdpo.data import read_jsonl
from prefdpo.runtime import MemoryWatch, machine, seed_everything, write_json

# Overridable so one or two variations can be tried and judged on the DPO validation split only.
LEARNING_RATE = float(os.environ.get("DPO_LR", "5e-5"))
BETA = float(os.environ.get("DPO_BETA", "0.1"))
EPOCHS = 1
BATCH = 2
GRAD_ACCUM = 4
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05, "target_modules": "all-linear"}


def to_conversational(pairs: list[dict]) -> Dataset:
    return Dataset.from_list(
        [
            {
                "prompt": p["prompt"],
                "chosen": [{"role": "assistant", "content": p["chosen"]}],
                "rejected": [{"role": "assistant", "content": p["rejected"]}],
            }
            for p in pairs
        ]
    )


class MemoryCallback(TrainerCallback):
    def __init__(self, watch: MemoryWatch) -> None:
        self.watch = watch

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % 10 == 0:
            self.watch.sample()
            torch.mps.empty_cache()


def main() -> None:
    seed_everything(config.SEED)
    train = read_jsonl(config.data_dir() / "dpo_train.jsonl")
    tok = policy.load_tokenizer()
    model = policy.load_model()
    watch = MemoryWatch()
    work = config.checkpoints_dir() / "dpo"

    args = DPOConfig(
        output_dir=str(work),
        learning_rate=LEARNING_RATE,
        beta=BETA,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        max_length=config.DPO_MAX_TOTAL_TOKENS,
        bf16=False,
        gradient_checkpointing=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=config.SEED,
        data_seed=config.SEED,
    )
    trainer = DPOTrainer(
        model=model,
        args=args,
        train_dataset=to_conversational(train),
        processing_class=tok,
        peft_config=LoraConfig(task_type="CAUSAL_LM", **LORA),
        callbacks=[MemoryCallback(watch)],
    )
    start = time.perf_counter()
    trainer.train()
    seconds = round(time.perf_counter() - start, 1)
    watch.sample()

    out = config.adapter_dir()
    if out.exists():
        shutil.rmtree(out)
    trainer.model.save_pretrained(str(out))
    log = [
        {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}
        for row in trainer.state.log_history
        if "loss" in row
    ]
    write_json(
        config.results_dir() / "dpo_train.json",
        {
            "policy_model": config.POLICY_ID,
            "policy_revision": config.POLICY_REVISION,
            "train_pairs": len(train),
            "hyperparameters": {
                "method": "DPO, sigmoid loss (TRL DPOTrainer)",
                "beta": BETA,
                "learning_rate": LEARNING_RATE,
                "epochs": EPOCHS,
                "batch_pairs": BATCH * GRAD_ACCUM,
                "scheduler": "cosine, 10% warmup",
                "lora": LORA,
                "reference_model": "the same base weights with the adapter switched off",
                "max_length_tokens": config.DPO_MAX_TOTAL_TOKENS,
                "precision": "float32",
                "seed": config.SEED,
            },
            "optimizer_steps": trainer.state.global_step,
            "train_seconds": seconds,
            "log": log,
            "memory": watch.report(),
            "machine": machine(),
        },
    )
    print(f"done in {seconds:.0f}s, {trainer.state.global_step} steps")


if __name__ == "__main__":
    main()
