# SFT-only results

Qwen3-30B-A3B-Instruct after SFT only (no RL), on FukuyamaBench Set A (78 cases).
8 samples/case (first greedy, other 7 at temperature 0.7), thinking off for the SFT and GSPO models. The response limit is not recorded in the
output files; the inference script used 14000 tokens by default.

Exact match, re-scored from the raw outputs on 2026-11-28 with two evaluators
(original = the evaluator used when the runs were made; current = `eval/` in this repo at `5e59f37`):

| Model | Original pass@1 / 3 / 5 / 8 | Current pass@1 / 3 / 5 / 8 |
|---|---|---|
| Qwen3-30B-A3B (base, via API; see `../README.md`) | 6.9 / 8.6 / 9.0 / 9.0 | 5.8 / 7.4 / 7.7 / 7.7 |
| **SFT HQ** (paper SFT base) | 4.8 / 8.3 / 9.3 / 10.3 | 3.2 / 5.8 / 6.7 / 7.7 |
| SFT HQ v2 | 2.4 / 5.4 / 7.7 / 10.3 | 0.8 / 2.5 / 4.2 / 6.4 |
| SFT HQ → GSPO v6 ep3 (paper) | 8.3 / 12.1 / 13.9 / 15.4 | 6.8 / 9.8 / 10.9 / 11.5 |

All values are percentages. SFT alone is below the base model on pass@1 with both evaluators.

"Current" used the matching rule that also rejected any predicted species outside a step's
ground-truth products; `--bounded` reproduces it. Under the present default, which ignores such
extra species, only SFT HQ v2 changes, to 1.4 / 3.8 / 5.8 / 7.7.

Correction: an earlier version of this file gave SFT HQ as 2.7% pass@1 and 5.1% pass@8, copied from
the experiment log. Those values do not reproduce from `sft_hq/outputs_A_s8.json`; the cause is unknown.

## Recipes

| | SFT HQ | SFT HQ v2 |
|---|---|---|
| Data | 3,650 = 2,353 FlowER (≤25 heavy atoms, 3–10 steps, valid SMILES, dedup) + 1,297 external | SFT HQ + 124 Gemini-3.1-Pro named-reaction mechanisms (16 families) = 3,774 |
| Training | full FT, full LM loss, LR 1e-5 cosine, warmup 100, bsz 16, 3 ep (687 steps), max_len 16384 (`train/run_sft_hq.sh`) | **Inferred, not confirmed:** 3 ep (708 steps), LR 1e-5 constant with warmup 50, bsz 16, max_len 16384, `assistant_only_loss` |

- **HQ v2 config:** no training log was found for the evaluated run. The epoch count is inferred from
  the step count and the rest from the training script, whose defaults may have changed since.
- **Malformed data:** 332 external samples in each dataset (9.1% of HQ, 8.8% of HQ v2) had malformed
  targets (truncated, no `## Result`, or unparseable JSON). They were repaired on 2026-03-21, after the
  SFT HQ training and the HQ v2 evaluation.
- Whether the Hugging Face `johnny-w/flower` configs hold the pre- or post-repair data was not checked.

## Files

- `sft_hq/outputs_A_s8.json`: raw generations (each case has `predictions` and `ground_truth_pathway`)
- `sft_hq/train.log`: training log (final train_loss 0.164)
- `sft_hq_v2/outputs_A_s8.json`: raw generations
- `sft_hq_v2/eval_report.txt`, `eval_report_detailed.json`: original-evaluator report

To re-score, run from the repo root with absolute paths (the evaluator resolves relative paths
against `eval/`):

```bash
python eval/eval_infer_pathway.py \
  --mechanisms_dir "$PWD/fukuyama_bench/mechanisms" \
  --result_file "$PWD/results/sft/sft_hq/outputs_A_s8.json" \
  --output_path "$PWD/report.txt"
```
