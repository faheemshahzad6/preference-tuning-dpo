"""Pairwise (Bradley-Terry) reward model on a small encoder: one scalar score per answer."""

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from prefdpo import config


def load_tokenizer(path: str = config.REWARD_BASE_ID, revision: str | None = config.REWARD_BASE_REVISION):
    tok = AutoTokenizer.from_pretrained(path, revision=revision)
    # Keep the end of long conversations: the answer being judged sits at the end.
    tok.truncation_side = "left"
    return tok


def load_model(path: str = config.REWARD_BASE_ID, revision: str | None = config.REWARD_BASE_REVISION):
    # Eager attention measured faster than SDPA for training on MPS here (2.4 s vs 3.0 s per batch).
    return AutoModelForSequenceClassification.from_pretrained(
        path, revision=revision, num_labels=1, attn_implementation="eager"
    )


def pairwise_loss(chosen: torch.Tensor, rejected: torch.Tensor) -> torch.Tensor:
    """-log sigmoid(r_chosen - r_rejected), the Bradley-Terry negative log-likelihood."""
    return -F.logsigmoid(chosen - rejected).mean()


def encode(tok, texts: list[str], device: torch.device) -> dict:
    batch = tok(texts, padding=True, truncation=True, max_length=config.RM_MAX_TOKENS, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def score(model, tok, texts: list[str], device: torch.device, batch_size: int = 32) -> list[float]:
    model.eval()
    out: list[float] = []
    for i in range(0, len(texts), batch_size):
        logits = model(**encode(tok, texts[i : i + batch_size], device)).logits.squeeze(-1)
        out.extend(logits.float().cpu().tolist())
    return out
