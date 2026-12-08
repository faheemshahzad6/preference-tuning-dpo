# Third-party notices

The code in this repository is original and released under the MIT licence (see `LICENSE`). It uses the
following libraries, models and data through their public interfaces. None of their files are copied into
this repository, except where stated.

## Data

- **Anthropic hh-rlhf**, subset `helpful-base`, revision `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa`.
  https://huggingface.co/datasets/Anthropic/hh-rlhf. Licence: MIT, as declared on the dataset card.
  Described in Bai et al., "Training a Helpful and Harmless Assistant with Reinforcement Learning from Human
  Feedback" (2022), https://arxiv.org/abs/2204.05862. The dataset card says the data are meant for training
  preference or reward models for RLHF and not for supervised training of dialogue agents; this project uses
  them only for a reward model and for DPO. The card also warns that the data can contain offensive or
  upsetting content. `samples/side_by_side.md` and `results/generations.jsonl` quote prompts from the test
  split.

## Models

- **Qwen2.5-0.5B-Instruct** by the Qwen team, Alibaba Cloud, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`. https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct.
  Licence: Apache License 2.0 (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE).
  The LoRA adapter in `adapters/dpo-lora` is a derivative of this model and is shared under the same
  Apache-2.0 terms; it was trained by Coreferent with DPO as described in `README.md`.
- **ModernBERT-base** by Answer.AI and LightOn, revision `8949b909ec900327062f0ebf497f51aef5e6f0c8`.
  https://huggingface.co/answerdotai/ModernBERT-base. Licence: Apache License 2.0.

## Libraries

| Library | Version | Licence | Link |
|---|---|---|---|
| PyTorch | 2.15.0 | BSD-3-Clause, with bundled components under their own licences | https://github.com/pytorch/pytorch |
| Transformers | 5.27.0 | Apache-2.0 | https://github.com/huggingface/transformers |
| TRL | 1.19.0 | Apache-2.0 | https://github.com/huggingface/trl |
| PEFT | 0.22.0 | Apache-2.0 | https://github.com/huggingface/peft |
| Datasets | 5.2.0 | Apache-2.0 | https://github.com/huggingface/datasets |
| Accelerate | 1.16.0 | Apache-2.0 | https://github.com/huggingface/accelerate |
| pytest | 9.2.0 | MIT | https://github.com/pytest-dev/pytest |
| Ruff | 0.17.6 | MIT | https://github.com/astral-sh/ruff |
| uv | 0.13.9 | Apache-2.0 or MIT | https://github.com/astral-sh/uv |
