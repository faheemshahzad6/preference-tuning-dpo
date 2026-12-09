# Preference tuning with DPO and a pairwise reward model

Built and measured by [Coreferent](https://www.coreferent.com): what a small reward model and DPO learn from human preference pairs, and where a length bias creeps in. Write-up: [coreferent.com/work/preference-tuning-dpo](https://www.coreferent.com/work/preference-tuning-dpo). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository shows preference tuning, the practical form of RLHF, at laptop scale and with every number
measured by the code here. It has two parts. First, a small encoder (ModernBERT-base) learns from human
preference pairs in Anthropic's hh-rlhf data to predict which of two answers people chose. Second, a small
chat model (Qwen2.5-0.5B-Instruct) is tuned with Direct Preference Optimization (DPO) on other pairs from the
same data, and is compared with the untuned model on held-out test data. On 2,329 held-out human pairs the
reward model picks the human-preferred answer 65.6% of the time, against 50% for chance and 59.7% for always
choosing the longer answer. On 500 held-out pairs, DPO moved the chat model's mean preference margin from
-26.18 nats before tuning to -23.75 nats after (a change of +2.43 nats, 95% interval +1.76 to +3.12), so the
tuned model shifted toward the answers people preferred. Judged by our own reward model on 100 held-out
prompts, however, the tuned model wins only 41% of the time, because it writes shorter answers and that reward
model leans toward longer ones; the results section explains why we trust the margin more.

## Results

<!-- results:start -->
**Part 1: reward model.** Accuracy at picking the human-preferred answer on 2,329 held-out test pairs (95% bootstrap interval in brackets).

| Method | Accuracy on held-out pairs |
|---|---|
| Chance | 50.0% |
| Always prefer the longer answer | 59.7% (57.8% to 61.7%) |
| Reward model, 4,000 training pairs | 65.6% (63.7% to 67.6%) |

**Part 2: DPO.** The untuned and the DPO-tuned model on held-out test data. The margin is the log-probability the model gives the human-preferred reference answer minus the rejected one, averaged over 500 test pairs.

| Measure | Untuned model | DPO-tuned model |
|---|---|---|
| Mean preference margin | -26.18 nats | -23.75 nats |
| Pairs where the preferred answer is more likely | 40.8% | 42.4% |
| Mean reward-model score of its own answers (100 prompts) | 2.75 | 2.76 |
| Mean answer length | 649 characters | 517 characters |

Change in margin: +2.43 nats (95% interval +1.76 to +3.12 nats); the margin grew on 60.4% of the pairs.

Reward-model win rate of the tuned model over the untuned one: 41.0% (39 wins, 4 ties, 57 losses, over 100 prompts; 95% interval 32.0% to 50.0%). The tuned answer is longer on 23.0% of prompts, and the reward model picks the longer of the two answers on 69.5% of the prompts where the two answers differ in length and score.

**Split sizes (pairs).** Reward model: 4,000 train, 500 validation, 2,329 test. DPO: 800 train, 200 validation, 500 test pairs for the margin, 100 test prompts for generation.

**Wall-clock time on the machine below (GPU shared with other jobs).** Data 6 s; baselines 229 s; reward model training 20.9 min; DPO training 16.5 min (100 optimizer steps); evaluation 11.2 min. Peak GPU memory as sampled: reward model 12.0 GB, DPO 12.7 GB, evaluation 13.6 GB. Machine: Apple M3 Max, PyTorch 2.15.0 on mps.
<!-- results:end -->

**How to read this.** The margin is the measure that needs no judge: on test pairs the model never saw, tuning
made the human-preferred answer more likely relative to the rejected one, and the 95% interval of the change
stays above zero. The margin is still negative after tuning because it sums log-probabilities over tokens, and
the preferred answers in this data are longer on average (in the DPO training pairs they are longer in 56% of
pairs), so they start out less likely as a whole. The reward-model win rate points the other way and should
not be read as "people would prefer the untuned model". The hh-rlhf answers are short (about 220 characters on
average in the DPO training pairs) while the untuned Qwen model writes about 650 characters, so DPO also
pulled the model toward the shorter style of the data. The reward model, which learned some of the length
habit itself, picks the longer answer most of the time. The mean reward score is almost the same for both
models, so the tuned model loses more often but wins by larger amounts than it loses. Greedy answers stop at
192 new tokens, which cuts off some of the untuned model's longer lists; that is visible in the samples.

The 20 side-by-side answers in `samples/side_by_side.md` and all 100 in `results/generations.jsonl` can be
read by hand. The raw numbers behind every table are in `results/*.json`; the tables above are written from
those files by `scripts/06_make_tables.py`.

## Run it yourself

You need a Mac with Apple silicon (or a Linux machine; it falls back to the CPU, which is much slower),
[uv](https://docs.astral.sh/uv/), about 5 GB of disk for models and data, and no accounts or API keys.

```bash
git clone <this repository>
cd preference-tuning-dpo
uv sync
uv run pytest                      # unit tests, a few seconds
SMOKE=1 bash scripts/run_all.sh    # the whole pipeline on a tiny slice, about 3 minutes, writes to smoke/
bash scripts/run_all.sh            # the real run, about 60 minutes on a shared Apple M3 Max
```

`scripts/run_all.sh` runs the six stages in order. Each can also be run on its own:

| Stage | Command | What it does |
|---|---|---|
| 1 | `uv run python scripts/01_data.py` | Downloads hh-rlhf (helpful-base) at a pinned revision, parses it, cuts fixed splits |
| 2 | `uv run python scripts/02_baselines.py` | Measures the length rule and the untuned model's margins before any training |
| 3 | `uv run python scripts/03_train_reward_model.py` | Trains the reward model and scores the test pairs once |
| 4 | `uv run python scripts/04_train_dpo.py` | Tunes the chat model with DPO and saves the LoRA adapter |
| 5 | `uv run python scripts/05_evaluate.py` | Margins after tuning, answers from both models, reward-model judging |
| 6 | `uv run python scripts/06_make_tables.py` | Rewrites the results block in this README from `results/*.json` |

The package caps PyTorch's Apple GPU memory at about 16 GB (`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.15`, set in
`src/prefdpo/__init__.py`), so the run can share a machine with other work. The trained LoRA adapter (17 MB)
is committed in `adapters/dpo-lora`, so stage 5 can be checked without running stage 4. The reward model
(about 600 MB) is not committed; stage 3 rebuilds it.

## How it works

**The data.** hh-rlhf holds conversations between a person and an assistant. Each row has two versions of
the conversation that differ only in the last assistant answer, and a crowd worker chose one of them. We use
the helpfulness subset only, split each row into the shared conversation (the prompt) and the two answers, and
drop rows where the two versions do not share a prompt or the answers are identical. The official test split
is our test set. Test rows whose exact prompt also appears in the training split are removed. Training rows
are shuffled once with a fixed seed and cut into separate, non-overlapping groups: one for the reward model,
one for its validation, one for DPO and one for DPO validation. The reward model and DPO never see the same
pair, and neither sees a test pair.

**Part 1, the reward model.** ModernBERT-base reads the conversation and one answer and gives back one number.
For each training pair, the model scores the chosen and the rejected answer, and the loss pushes the chosen
score above the rejected one (the Bradley-Terry loss, which is the reward-model loss used in RLHF). It reads
at most the last 256 tokens: long conversations are cut from the start, never the end, so the answer being
judged is always seen. It is measured on the held-out test pairs as the share of pairs where it scores the
human-chosen answer higher. We compare it with chance (50%) and with a rule that always prefers the longer
answer, because answer length is the cheapest signal a model can learn instead of quality.

**Part 2, DPO.** DPO tunes a chat model directly on preference pairs, without training a separate reward
model or running reinforcement learning: it raises the probability of the chosen answer relative to the
rejected one, measured against a frozen copy of the starting model so it cannot drift far. We use TRL's
`DPOTrainer` with a LoRA adapter (rank 8 on every linear layer), so only about 4.4 million of the model's
500 million weights are trained and the frozen copy is simply the model with the adapter switched off.
Pairs longer than 384 tokens are dropped rather than cut, so no answer is ever truncated.

**Three measures for Part 2, and how much to trust each.**

1. *Preference margin on held-out pairs.* For each test pair, we compute how likely the model finds the
   human-chosen reference answer and the rejected one, and take the difference of the two log-probabilities.
   If tuning worked, this margin grows. It needs no judge and no generation, it uses human labels the model
   never trained on, and it is the number in this repository we trust most. It is measured in nats (natural
   log units), summed over the answer's tokens.
2. *Reward-model win rate.* Both models answer 100 held-out prompts with greedy decoding, so the same weights
   always give the same text, and the reward model from Part 1 says which answer people would prefer. This
   is a weak judge: the reward model was trained on the same kind of data the DPO model was tuned on, it is
   only modestly better than the length rule at predicting people, and it may reward the same surface habits
   (length, tone) that DPO learns. A high win rate here can mean the tuned model learned what the reward
   model likes rather than what people like. We report the answer lengths next to it for that reason.
3. *Side-by-side samples.* Twenty pairs of answers to read yourself, in `samples/side_by_side.md`.

**Key decisions and why.**

- *hh-rlhf, helpful-base.* Its preferences come from people rather than from another model's ratings, it is
  MIT licensed, and the dataset card names reward models and RLHF as its intended use. We left out the
  harmlessness subset so that the tuned model is pushed toward helpfulness only.
- *Small models, chosen for the laptop.* A 0.5 billion parameter chat model and a 150 million parameter
  encoder fit in 16 GB of GPU memory and train in under an hour each on a shared Apple M3 Max. On this
  machine the cost of DPO is dominated by the 152,000-word vocabulary of the chat model: every token produces
  152,000 scores for the chosen answer, the rejected answer and the frozen copy. That is why DPO uses 800
  pairs, fed 2 pairs at a time with 8 pairs per optimizer step.
- *No tuning on the test set.* All settings were fixed before the real run. The one change during it: the
  first reward-model attempt ran out of its 16 GB memory cap at step 425 of 500, before any test score existed,
  so its input was cut from 384 to 256 tokens and it was run again from the start. No variation of the DPO
  settings was tried. Stage 5 also reports the margin
  on the 200 DPO validation pairs, which is the split any change to the settings would be judged on.
- *Summed log-probabilities.* DPO itself works on summed log-probabilities, so the margin uses the same
  quantity. A side effect is that a longer answer gets a lower log-probability simply because it has more
  tokens, which is why the untuned model's margin starts out negative: the human-chosen answers in this data
  tend to be longer.

## What this does not show

- It is one run with one seed, one model of each kind and one set of settings. We did not measure how much
  the numbers move with a different seed.
- The data is small by any standard: 4,000 pairs for the reward model and 800 for DPO, from one public
  dataset collected in 2022 with an older assistant. Real projects use the client's own data and many more
  pairs.
- Win rates come from our own reward model, not from people or from a stronger judge. No person rated the
  generated answers.
- It does not show that the tuned model is safer, more truthful or better in general. It shows that, on
  held-out pairs of this one dataset, the tuned model moves toward the answers people preferred.
- The DPO margin and the generations cover only conversations short enough for the 384-token limit, so
  long multi-turn conversations are not represented in Part 2.
- Laptop scale: a 0.5 billion parameter model with a LoRA adapter, not a full fine-tune of a production-size
  model. Timings come from an Apple M3 Max whose GPU was shared with other jobs, so they are not a
  benchmark.

## Built on

| Item | What it is used for | Licence | Link |
|---|---|---|---|
| Anthropic hh-rlhf (helpful-base) | Human preference pairs for training and testing | MIT | https://huggingface.co/datasets/Anthropic/hh-rlhf |
| Qwen2.5-0.5B-Instruct | The chat model tuned with DPO | Apache-2.0 | https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct |
| ModernBERT-base | The encoder under the reward model | Apache-2.0 | https://huggingface.co/answerdotai/ModernBERT-base |
| TRL 1.19.0 | `DPOTrainer` | Apache-2.0 | https://github.com/huggingface/trl |
| Transformers 5.27.0 | Model loading, tokenisation, generation | Apache-2.0 | https://github.com/huggingface/transformers |
| PEFT 0.22.0 | LoRA adapter | Apache-2.0 | https://github.com/huggingface/peft |
| Datasets 5.2.0 | Dataset download | Apache-2.0 | https://github.com/huggingface/datasets |
| Accelerate 1.16.0 | Device handling inside the trainer | Apache-2.0 | https://github.com/huggingface/accelerate |
| PyTorch 2.15.0 | Training on the Apple GPU (MPS) | BSD-3-Clause | https://github.com/pytorch/pytorch |
| uv, pytest, Ruff | Environment, tests, lint | Apache-2.0 or MIT, MIT, MIT | https://github.com/astral-sh/uv |

The DPO method is from Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a
Reward Model" (2023), https://arxiv.org/abs/2305.18290. The data is from Bai et al. (2022),
https://arxiv.org/abs/2204.05862. Details and required notices are in `NOTICE.md`.

## Licence

The code is released under the MIT licence; see `LICENSE`. The LoRA adapter in `adapters/dpo-lora` is a
derivative of Qwen2.5-0.5B-Instruct and follows its Apache-2.0 licence. Data and models keep their own
licences, listed above.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
