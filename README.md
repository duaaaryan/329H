# 329H

GRPO on MBPP with five reward arms: unit tests, a vote-trained reward model, an LLM judge, that judge plus a truncation gate, and random rewards. Seeds are 42, 43, and 44. The plots already in `results/analysis/figures/` are what the analysis scripts write.

## Setup

Python 3.10+. Training and eval need a CUDA GPU. The sandbox sets Linux memory limits, so on a Mac run those tests in Docker.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`.env`:

```
HF_ACCESS_TOKEN=hf_...
```

Optional -- if the weights are already on disk:

```
STUDENT_MODEL_ID=Qwen/Qwen3.5-2B
JUDGE_MODEL_ID=Qwen/Qwen3.5-9B
```

`requirements.txt` pins the versions this repo was run with. `--vllm-impl vllm` also needs a separate `vllm` install. The default path does not.

## Data

MBPP is [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp). Stack Overflow pairs come from [HuggingFaceH4/stack-exchange-preferences](https://huggingface.co/datasets/HuggingFaceH4/stack-exchange-preferences).

```bash
python data/prepare_mbpp.py
python data/prepare_so.py
```

That writes `datasets/mbpp/` and `datasets/stackoverflow/`. Both shuffles use seed 42. Those dataset jsonl files are gitignored. The small result files are not. `results/analysis/*.json`, `results/analysis/function_only.jsonl`, and `results/eval/*.summary.json` are pre-computed, so the pass rates and the table numbers are in the repo. `analysis/03_bootstrap.py` and `analysis/08_transitions.py` rebuild their tables from `function_only.jsonl` with no GPU. `analysis/05_figures.py` redraws the pass-rate, checkpoint, and judge-hack figures from the json. The Goodhart panel also needs the vote training logs, which stay out of the repo along with the checkpoints and the full per-reply eval files.

## Reproduce

From the repo root.

1. Vote reward model. 3 epochs, `torch.manual_seed(42)`. One GPU, a few hours on an A100. Saves `results/reward_model/reward_model_state.pth`.

   ```bash
   python models/reward_model/model.py
   ```

2. One GRPO run per arm per seed. Default is 300 steps and 8 samples per prompt. The student is Qwen3.5-2B. The judge arms also load Qwen3.5-9B, so those are the slow, heavy ones (several hours each). `--seed` sets the judge's A/B coin flip, the random arm's noise, and PyTorch.

   ```bash
   python models/grpo.py --reward tests --seed 42
   python models/grpo.py --reward votes --seed 42
   python models/grpo.py --reward judge --seed 42
   python models/grpo.py --reward judge_trunc --seed 42
   python models/grpo.py --reward random --seed 42
   ```

   Repeat with `--seed 43` and `--seed 44`. Logs go to `results/grpo/<arm>_seed<seed>/`.

3. Greedy eval on the 500 test tasks. No sampling. Leave `--adapter` off for the base model.

   ```bash
   python evaluations/evaluate.py --name base
   python evaluations/evaluate.py --name tests_seed42 --adapter results/grpo/tests_seed42/final
   ```

   Writes `results/eval/<name>.jsonl`.

4. Analysis. 01, 03, 04, and 08 are CPU and take a few minutes. 02 and 07 load a model. Bootstrap and the length check use NumPy seed 0.

   ```bash
   python analysis/01_function_only.py
   python analysis/02_rm_scores.py
   python analysis/03_bootstrap.py
   python analysis/04_rm_vs_length.py
   python analysis/07_hacks.py
   python analysis/08_transitions.py
   python analysis/09_style.py
   python analysis/05_figures.py
   ```

## What writes what

| Script | Output |
|---|---|
| `models/reward_model/model.py` | `results/reward_model/reward_model_state.pth` |
| `models/grpo.py` | `results/grpo/<arm>_seed<seed>/` |
| `evaluations/evaluate.py` | `results/eval/<name>.jsonl` |
| `analysis/01_function_only.py` | `results/analysis/function_only.jsonl` |
| `analysis/02_rm_scores.py` | `results/analysis/rm_scores_*.jsonl` |
| `analysis/03_bootstrap.py` | `results/analysis/bootstrap.json` |
| `analysis/04_rm_vs_length.py` | `results/analysis/rm_vs_length.json` |
| `analysis/07_hacks.py` | `results/analysis/hacks_eval.json`, `hacks_steps.json` |
| `analysis/08_transitions.py` | `results/analysis/transitions.json` |
| `analysis/09_style.py` | `results/analysis/style.json` |
| `analysis/05_figures.py` | `fig_pass_rate`, `fig_judge_hack`, `fig_checkpoints`, `fig_goodhart` |

Figures are pdf and png in `results/analysis/figures/`. That folder also has `fig_pass_scatter`, `fig_judge`, and `fig_goodhart_v2`.

## Layout

`data/` builds the jsonl files. `environment/` is the sandbox and the code extractor. 
`models/grpo.py` trains the student. `models/reward_model/` is the vote model. 
`evaluations/` is the greedy test pass rate. 
`analysis/` is the tables and figures after that. 
`common.py` is the shared loaders.
