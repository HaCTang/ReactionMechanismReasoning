# Raw model outputs on FukuyamaBench

- `base/`: base Qwen3-30B-A3B, Sets A/B/C
- `sft/`: SFT only, Set A (see `sft/README.md`)
- `gspo_v6_ep3/`: SFT HQ → GSPO v6 ep3 (paper model), Sets A/B/C

8 samples per case: the first is greedy (temperature 0), the other 7 use temperature 0.7.

Exact match pass@1 / 3 / 5 / 8 (%), re-scored on 2026-11-28 from these files
(original = evaluator used when the runs were made; current = `eval/` in this repo):

| Model | Set | Original | Current |
|---|---|---|---|
| base | A | 6.9 / 8.6 / 9.0 / 9.0 | 5.8 / 7.4 / 7.7 / 7.7 |
| base | B | 3.8 / 4.5 / 4.6 / 4.6 | 3.4 / 4.3 / 4.5 / 4.6 |
| base | C | 0.9 / 0.9 / 0.9 / 0.9 | 0.9 / 0.9 / 0.9 / 0.9 |
| GSPO v6 ep3 | A | 8.3 / 12.1 / 13.9 / 15.4 | 6.8 / 9.8 / 10.9 / 11.5 |
| GSPO v6 ep3 | B | 2.6 / 3.5 / 4.1 / 4.6 | 1.5 / 2.1 / 2.5 / 3.1 |
| GSPO v6 ep3 | C | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

"Current" used the matching rule that also rejected any predicted species outside a step's
ground-truth products; `--bounded` reproduces it. Under the present default, which ignores such
extra species, all six rows are unchanged; any-checkpoint pass@1 rises by 0.2 to 1.9 points.

**Not the same inference setup:** the base outputs came from the SiliconFlow API model
`Qwen/Qwen3-30B-A3B` (code limit 32768 tokens, thinking not explicitly disabled). The SFT and GSPO
outputs came from local vLLM (limit 14000 tokens, thinking disabled). SFT started from
Qwen3-30B-A3B-Instruct. The outputs contain no `<think>` text for base.
