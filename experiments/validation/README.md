# Additional experiments

Run in a working copy of the project after notebooks 01–11. The source bundle omits recordings, weights, trial arrays and labels. Keep the notebook cells unchanged because train.py reuses the data preparation and training cells in notebook 04 directly. The original run used the existing Python 3.14 environment on Apple silicon with Metal available. Paths below assume the project root and an activated environment. The earlier analysis and publication figures stay in their original directories.

Obtain the [competition organisers’ public labels](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip) and place the unexpanded ZIP at results/validation/true_labels.zip. Include both sessions A01 through A09 in data/raw/bci_iv_2a. Verify the archive checksum against check.py. Use a fresh results/validation folder for a new run. The training script reuses completed checkpoints if present.

```sh
python experiments/validation/prepare.py
python experiments/validation/train.py
python experiments/validation/classical.py
python experiments/validation/network.py
python experiments/validation/analyse_validation.py
python experiments/validation/latency.py
python experiments/validation/check.py
python experiments/validation/abstract.py
python experiments/validation/figures.py
python -m pytest -q
```

The check compares the original session T contrasts with reports/examiner_review/contrasts.csv, included with the bundle. This is a fixed reference for the original environment. Different numerical backends can change training and floating-point results. The reference report uses seed 42 for both sessions and keeps seeds 43–47 separate. Run latency.py without other experiments in progress. For this report the final timing pass followed training and inference. Results are descriptive. A pilot timing check initially selected both clean and 0 dB rows for level zero. The lookup now selects the experiment as well as the level. All recorded decisions matched the reference.

Per-trial arrays stay local. The aggregate session and training summaries use pooled macro F1 on a 0–100 scale. Individual model records use 0–1 for macro_f1. For the zero treatment, band powers are floored before the logarithm. In the zero rows of training_seeds.csv, net_wins and net_minus_svm use the mean-filled SVM as the reference. Reconstructed rows compare two reconstructed inputs. The timing figures in the paper refer to CPU calls, distinct from Metal training and evaluation. The recovery timer includes solving the coefficients with the training Gram matrix already available.
