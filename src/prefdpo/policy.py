"""The small chat model: loading, answer log-probabilities and greedy generation."""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from prefdpo import config


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(config.POLICY_ID, revision=config.POLICY_REVISION)
    tok.padding_side = "left"
    return tok


def load_model(adapter_path=None):
    model = AutoModelForCausalLM.from_pretrained(config.POLICY_ID, revision=config.POLICY_REVISION, dtype=torch.float32)
    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
        model = model.merge_and_unload()
    return model


def _ids(out) -> list[int]:
    return list(out["input_ids"] if not isinstance(out, list) else out)


def prompt_and_answer_ids(tok, prompt: list[dict], answer: str) -> tuple[list[int], list[int]]:
    """Token ids of the templated prompt and of the answer that follows it, end-of-turn token included."""
    prompt_ids = _ids(tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True))
    full_ids = _ids(tok.apply_chat_template(prompt + [{"role": "assistant", "content": answer}], tokenize=True))
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template does not extend the prompt with the answer")
    answer_ids = full_ids[len(prompt_ids) :]
    # Drop the trailing newline after the end-of-turn marker; the model is never asked to predict it.
    while answer_ids and answer_ids[-1] != tok.convert_tokens_to_ids("<|im_end|>"):
        answer_ids = answer_ids[:-1]
    return prompt_ids, answer_ids


@torch.no_grad()
def answer_logprobs(model, tok, items: list[tuple[list[dict], str]], device, batch_size: int = 8) -> list[float]:
    """Summed log-probability of each answer given its prompt."""
    model.eval()
    out: list[float] = []
    for i in range(0, len(items), batch_size):
        chunk = [prompt_and_answer_ids(tok, p, a) for p, a in items[i : i + batch_size]]
        width = max(len(p) + len(a) for p, a in chunk)
        input_ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        answer_mask = torch.zeros((len(chunk), width), dtype=torch.bool)
        for row, (p, a) in enumerate(chunk):
            seq = p + a
            input_ids[row, : len(seq)] = torch.tensor(seq)
            attention[row, : len(seq)] = 1
            answer_mask[row, len(p) : len(seq)] = True
        input_ids, attention, answer_mask = input_ids.to(device), attention.to(device), answer_mask.to(device)
        logits = model(input_ids=input_ids, attention_mask=attention).logits[:, :-1].float()
        token_lp = torch.gather(F.log_softmax(logits, dim=-1), 2, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        out.extend((token_lp * answer_mask[:, 1:]).sum(-1).cpu().tolist())
    return out


@torch.no_grad()
def generate(model, tok, prompts: list[list[dict]], device, batch_size: int = 8) -> list[str]:
    """Greedy decoding, so the same weights always give the same answer."""
    model.eval()
    texts: list[str] = []
    for i in range(0, len(prompts), batch_size):
        rendered = [
            tok.apply_chat_template(p, add_generation_prompt=True, tokenize=False) for p in prompts[i : i + batch_size]
        ]
        batch = tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        out = model.generate(
            **batch,
            max_new_tokens=config.GEN_MAX_NEW_TOKENS,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=tok.pad_token_id,
        )
        new = out[:, batch["input_ids"].shape[1] :]
        texts.extend(t.strip() for t in tok.batch_decode(new, skip_special_tokens=True))
    return texts
