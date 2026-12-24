# Pilot run (exploratory, kept as a record)

These scripts produced the numbers in the project plan's "What a pilot run already shows" section.
They are kept unchanged as evidence of what was run. They are not part of the `tabeval` package
and are not maintained.

| File | What it is |
| --- | --- |
| `pilot.py` | Random or future 60/20/20 split, with or without duration and the economic features: constant baseline, logistic regression, gradient boosting, and a PyTorch network over 5 seeds |
| `pilot_results.txt` | Saved output of `pilot.py` for all six combinations of split and feature set |
| `roll.py` | Six expanding windows: train on the first k tenths of the rows, test on the next tenth (k = 4..9), with fixed settings and no validation block |
| `roll_results.txt` | Output of `roll.py`, run on 2026-12-24 on the checksum-verified UCI file (`data/raw/bank-additional-full.csv`) |

Usage: `python pilot/pilot.py <csv> <random|temporal> <clean|leaky|nomacro>` and
`python pilot/roll.py <csv>`. `pilot.py` needs PyTorch.

## Caveats the report must state

- **The 2009–2010 test period has been seen.** These runs looked at the future split's test rows,
  so the final evaluation is not on fully untouched data.
- **Data copy.** `pilot_results.txt` came from a
  [Hugging Face copy](https://huggingface.co/datasets/mitansh77/bank-marketing-dataset) with the same
  row and input counts. `roll_results.txt` came from the verified UCI file and matches the plan's figures.
- **Light tuning.** Models were chosen on validation log loss, not average precision, the plan's
  primary metric, over a few settings. `roll.py` does no tuning.
- **The rolling design differs from `tabeval`.** `roll.py` uses 10 blocks and tests on blocks 5–10,
  with no validation block. `tabeval.splits.rolling_splits` uses 8 blocks, tests on blocks 3–8 and
  validates on the block before each test block, so its numbers will differ.
- **Collapsed probabilities on the future split.** Early stopping chose epoch 1 or 2 for the network,
  whose mean predicted yes rate was about 0.000. Logistic regression had a log loss of 3.05, against
  0.97 for the constant baseline. Part of the "worse than guessing" result comes from that collapse,
  not only from ranking.
