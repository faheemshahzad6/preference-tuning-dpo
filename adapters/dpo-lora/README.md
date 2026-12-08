# DPO LoRA adapter for Qwen2.5-0.5B-Instruct

A LoRA adapter (rank 8, alpha 16, every linear layer, 4,399,104 float32 weights) trained with DPO on 800
preference pairs from Anthropic hh-rlhf (helpful-base) by `scripts/04_train_dpo.py` in this repository.
Base model: Qwen/Qwen2.5-0.5B-Instruct, revision 7ae557604adf67be50417f59c2c2f167def9a775 (Apache-2.0).
This adapter is a derivative of that model and is shared under the same Apache-2.0 terms. See the
repository README for how it was trained and measured, and for what the results do not show.
