# Controlled follow-up to the motor imagery experiments

These are retrospective analyses. They reuse the existing recordings, fitted EEGNet checkpoint and primary test partition. Only the transfer experiment refits on participant-separated folds. No data are published by these scripts.

## Run locally

From the repository root with the project environment and outputs from notebooks 01–09 in place, run these commands in order.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python reports/research_paper/audit.py
.venv/bin/python reports/research_paper/check_imputation.py
.venv/bin/python experiments/robustness/shu.py
.venv/bin/python experiments/robustness/bci.py
.venv/bin/python experiments/robustness/transfer.py
.venv/bin/python experiments/robustness/recovery_error.py
.venv/bin/python experiments/robustness/analyse.py
```

Open notebook 11 to inspect the results. It can also rebuild missing experimental files. The scripts write to results/robustness_v2. Notebook 10 continues to describe the original protocol. Notebook 09 labels the historical SHU discrepancy and preserves its outputs as controls. Notebook 05 now computes the missing imputation table. Notebook 04 can reconstruct both index files from the original split recipe if absent and checks existing files rather than replacing them.

## Files and assumptions

- BCI inputs are in data/processed/bci_iv_2a, results/models and results/tables. All five clean prediction vectors must match the global trial IDs in the earlier prediction exports. The temporal model evaluates on CPU in inference mode.
- SHU inputs comprise the preprocessed NPZ, metadata, source partition indices, saved training and test frequency matrices and notebook 09 prediction and score exports. The original clean predictions, no-noise mean treatment and noisy floor treatments are verified against those records. The test features are independently extracted and compared with the saved array.
- The paired design uses an explicit ordered channel list. Welch features are channel-local. With a masked zero waveform, both log powers equal −12. The shortcut replacing those columns is tested against direct signal masking. The ridge estimator uses only the training second moment and retained signals. It is an offline comparison with known channel status.
- BCI draws use seed 20261218 for 30 masks per level, generated sequentially by level. Noise seeds are 20261219 to 20261238 with one base perturbation per draw, rescaled to each level. The SHU design reuses the historical seed 42. The transfer check uses the same five-electrode masks as the BCI follow-up. It uses no EEGNet predictions.
- Each prediction file uses the corresponding CSV row order. BCI stores rows in p, SHU stores predictions by zero-based row keys, and transfer contains p and a global trial-index matrix. BCI labels follow results/models/model_metadata.json. Preserve the trial files locally in accordance with the dataset terms.
- In the raw CSVs accuracy, balanced accuracy and macro_f1 are fractions. In bci_summary, pooled, sd and person_mean are macro F1 points, balanced is a fraction. The SHU summary stores fractions. Paired contrasts, individual and transfer summaries use points. Blank frequency separation for zeroed waveforms is deliberate because the missing features have zero within-class variance.
- analyse.py checks saved outputs before plotting. The intervals resample paired participant and draw indices independently, with 10,000 resamples and seed 20261222. They describe empirical uncertainty for fixed fits. They do not account for training variation or researcher selection. checksums.json fingerprints the scripts, generated CSV and NPZ files and BCI fitted artefacts.
- Tests verify the numerical transformations and split logic. Rebuilding the follow-up from saved intermediates does not establish a complete from-raw replication. Do not mix outputs from different training runs.
