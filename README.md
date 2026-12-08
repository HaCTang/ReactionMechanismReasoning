# ReactionMechanismReasoning

Code and benchmark assets for **Learning Mechanistic Reasoning for Chemical Reactions with Large Language Models**.

Trimmed for reproducibility: FukuyamaBench (JSON), benchmark construction, annotation → SFT → GSPO (**paper recipe only**), and evaluation.

## Layout

```
fukuyama_bench/     FukuyamaBench (319 cases) + construction scripts
annotation/         Gemini CoT annotation → TRL messages
train/              SFT (paper: SFT HQ)
rl/                 GSPO v6 only (paper SOTA)
eval/               Pathway inference + pass@k
data_prep/          Build Haocheng1/mech-infer-train-v1 (+ seeds)
results/            Raw outputs: base, SFT-only, GSPO v6 ep3
```

Case IDs encode partitions: **A**=78, **B**=131, **C**=110.

## Datasets

| Purpose | Hugging Face | Notes |
|---------|--------------|-------|
| Paper SFT | [`johnny-w/flower`](https://huggingface.co/datasets/johnny-w/flower) `sft_hq` | 3,650 |
| Paper RL | `johnny-w/flower` `rl_v6` | 2,000 → verl parquet |
| Diverse pre-annotation | [`Haocheng1/mech-infer-train-v1`](https://huggingface.co/datasets/Haocheng1/mech-infer-train-v1) | 10k trajectories |

```python
from datasets import load_dataset
sft = load_dataset("johnny-w/flower", "sft_hq", split="train")
rl  = load_dataset("johnny-w/flower", "rl_v6")
```

## Paper recipe

```
Qwen3-30B-A3B-Instruct
  → SFT on sft_hq (full LM loss, 3 ep)   → qwen3-30b-pathway-hq
  → GSPO v6 on rl_v6 (3 ep, reward v5)   → qwen3-30b-gspo-v6-ep3
```

Reported: **FukuyamaBench Set A exact pass@1 ≈ 8.3%**.

```bash
pip install -r requirements.txt
pip install -r train/requirements_hq_train_repro.txt   # pinned SFT stack

bash train/run_sft_hq.sh

# RL: install verl, then
git submodule update --init verl
# optional on CPU-RAM-tight nodes:
#   cd verl && git apply ../patches/verl_fsdp_offload_oom_fix.patch && cd ..
# Write data/verl_v6/{train,validation}.parquet from flower:rl_v6 (or rl/prepare_verl_data.py)
python rl/export_rl_v6_parquet.py
bash rl/run_gspo.sh
```

The RL reward (`rl/chemistry_rewards.py`, v6) judges each step with the
evaluation's matching function: every ground-truth step is a checkpoint, and a
predicted step matches when it contains the step's required species. RL ground
truth has no labels, so the required species is the largest species a step
forms (not present before it); step 1 reads the starting reactants from
`extra_info`, which both export scripts now write. The paper model was trained
with reward v5, which required each step to equal the ground-truth step as one
whole SMILES string; set `custom_reward_function.name=compute_score_v5` in
`rl/run_gspo.sh` to reproduce it.

Use **vLLM 0.14.x** with verl (newer versions can break weight sync).

## FukuyamaBench construction

Given reaction / mechanism figures from the workbook:

```bash
python fukuyama_bench/build/RxnIM.py
export GOOGLE_API_KEY=...
python fukuyama_bench/build/Gemini_mechanism_test.py
python fukuyama_bench/build/find_unbalanced_mechanisms.py
python fukuyama_bench/build/renew_mechanisms.py
python fukuyama_bench/build/renewfigure.py
python fukuyama_bench/build/Gemini_ckpt_generator.py
python fukuyama_bench/build/mapping_figures.py
```

Shipped cases (`fukuyama_bench/mechanisms/*/`) contain `mechanism.json`, `rxn.json`, `mapped_rxn.json`, `ckpt.txt` only (no PNGs).

## Evaluation

```bash
python eval/run_infer_pathway.py \
  -m vllm --vllm_url http://HOST:8000/v1 \
  --vllm_model checkpoints/qwen3-30b-gspo-v6-ep3-hf \
  -p A -w 3 --sample_size 8 \
  --mechanisms_dir fukuyama_bench/mechanisms

python eval/eval_infer_pathway.py \
  --mechanisms_dir fukuyama_bench/mechanisms \
  --result_file outputs/eval/pathway/<result>.json
```

**Starting reactants in the prompt.** By default (`--starting_reactants all`) the
prompt lists the step-1 reactants plus the reactants of the reaction scheme
(`reactions[].reactants` in `mechanism.json`) that they leave out, e.g. the
benzaldehyde of A020, which the mechanism only consumes in step 2. Reactions
run in consecutive segments add each segment's missing substrates in turn;
products of an earlier segment are never added, so no intermediate leaks into
the prompt. Reagents stay in the conditions text. Added species are written as
the mechanism draws them, without atom maps (the evaluator strips maps, so
scoring is unaffected). The rule lives in `eval/starting_reactants.py` and is
shared with `data_prep/build_training_dataset.py`, so training records that
have a reaction scheme get the same Starting Reactants. The original prompt
showed step-1 reactants only,
which left a later substrate out of 62 of the 319 cases (19%); base, SFT HQ and
GSPO v6 solve none of them in any of 8 samples. All results under `results/`
and in the paper used that prompt. Pass `--starting_reactants step1` to
reproduce them. Runs with the default prompt carry an `allsr` tag in their file
names.

Checkpoint matching is label-aware: a predicted step matches a ground-truth
step iff it contains at least the step's *required* species (its
`intermediate`-labeled products, or `product`-labeled if none, or its
largest product by heavy-atom count as a last resort). Other predicted
species, such as a starting reactant carried along unchanged, are not
penalized; the report counts matched checkpoints that have them, and mass and
charge balance is a separate question from step matching. Pass `--bounded` for
the earlier rule, which also rejected any species outside the step's full
product set, or `--strict` to require exact product-set equality, ignoring
labels. See `eval/matching.py`.

The report also checks, separately from matching, whether each predicted step
conserves atoms (hydrogen included) and charge. A step lists only its products,
so its reactants are inferred: some subset of the species available at that
point (the prompt's starting reactants plus earlier products not yet consumed,
and, without being used up, the reagents the conditions text names, taken from
`mechanism.json`) must have the same formula and charge as the products. The
reference pathways pass this check in 1947 of 1997 steps; the rest are steps the
data itself leaves unbalanced or unparsable. See `eval/balance.py`.

```bash
python -m pytest eval/test_matching.py eval/test_balance.py -v
```

Primary metric: unbiased exact-match **pass@1**.

## Optional: rebuild mech-infer-train-v1

Prefer downloading from HF. To rebuild from `data_prep/sources/`:

```bash
python data_prep/build_training_dataset.py --target 10000
python annotation/annotate_reaction.py --input ... --output ... \
  --prompts annotation/pathway_annotation_prompts.yaml
python annotation/convert_to_train.py --input ... --output ...
```

## Keys

Use env vars or local `*.key` files (gitignored):

- `GOOGLE_API_KEY` / `gemini.key`
- `HF_TOKEN` / `hf_token.key`
- `OPENAI_API_KEY`, `SILICONFLOW_API_KEY` (optional baselines)

## Citation

