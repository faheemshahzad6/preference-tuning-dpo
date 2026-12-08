"""Every fixed choice of the experiment in one place: ids, revisions, split sizes, seeds."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATASET_ID = "Anthropic/hh-rlhf"
DATASET_DIR = "helpful-base"
DATASET_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"

REWARD_BASE_ID = "answerdotai/ModernBERT-base"
REWARD_BASE_REVISION = "8949b909ec900327062f0ebf497f51aef5e6f0c8"

POLICY_ID = "Qwen/Qwen2.5-0.5B-Instruct"
POLICY_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"

SEED = 1234


@dataclass(frozen=True)
class Sizes:
    rm_train: int
    rm_val: int
    dpo_train: int
    dpo_val: int
    rm_test: int | None  # None means every usable pair in the official test split
    dpo_margin_eval: int
    gen_prompts: int


FULL = Sizes(rm_train=4000, rm_val=500, dpo_train=800, dpo_val=200, rm_test=None, dpo_margin_eval=500, gen_prompts=100)
SMOKE = Sizes(rm_train=64, rm_val=16, dpo_train=32, dpo_val=8, rm_test=32, dpo_margin_eval=16, gen_prompts=4)


def is_smoke() -> bool:
    return os.environ.get("SMOKE", "0") == "1"


def sizes() -> Sizes:
    return SMOKE if is_smoke() else FULL


def run_dir() -> Path:
    """Where data, checkpoints and results go; the smoke run is kept apart from the real one."""
    return ROOT / "smoke" if is_smoke() else ROOT


def data_dir() -> Path:
    return run_dir() / "data"


def results_dir() -> Path:
    path = run_dir() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoints_dir() -> Path:
    return run_dir() / "checkpoints"


def adapter_dir() -> Path:
    return run_dir() / "adapters" / "dpo-lora"


# Token budgets. The reward model keeps the last RM_MAX_TOKENS tokens; DPO pairs longer than the
# DPO limits are dropped, never truncated, so no answer is cut.
RM_MAX_TOKENS = 256
DPO_MAX_PROMPT_TOKENS = 256
DPO_MAX_TOTAL_TOKENS = 384
GEN_MAX_NEW_TOKENS = 192
