# Tier-2 speed options: compression cost (laptop, 2026-12-02)

Code: `custom_coder/experiments/hsc_v3` (HSC v2 + options `--update-every n`, `--k-line 1`; defaults give v2's
bitstream), harness `custom_coder/experiments/tier2_eval.py`. Five full HYPSO-1 captures, warm resets every
32 lines. Every run decoded and checked (lossless exact, max error <= 8): 100/100 OK.

Mean bits/sample over the 5 captures (% vs the same codec without the option):

| Codec | mode | base | P = 2 | weights updated every 2nd pixel | Golomb k fixed per line | all three |
|---|---|---|---|---|---|---|
| A2 | lossless | 7.1443 | +0.45% | +0.05% | +1.05% | +1.55% |
| A2 | max err 8 | 3.5746 | +0.83% | +0.21% | +0.75% | +1.69% |
| C2 | lossless | 6.9515 | +0.44% | +0.07% | +0.09% | +0.58% |
| C2 | max err 8 | 3.4086 | +0.68% | +0.56% | +0.18% | +1.10% |

Per-capture rows: `hypso1_tier2.csv`; run log: `run.log`.
