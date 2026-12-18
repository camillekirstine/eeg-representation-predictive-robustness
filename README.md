# EEG data representation and predictive robustness

How does an EEG classifier respond to noise or a missing electrode? This project compares band power and common spatial patterns with LDA and RBF SVM classifiers, alongside EEGNet. The main experiments distinguish the score under degradation from the change relative to clean recordings.

## Environment

The experiments used Python 3.14 on macOS with Apple silicon. From the project root on macOS or Linux, run

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[research]'
python -m pytest -q
```

The tests use synthetic examples and fixtures. To run the experiments, obtain authorised copies of the recordings separately. Keep the original file names and directory structures.

| Location | Inputs |
| --- | --- |
| `data/raw/bci_iv_2a/` | [BCI Competition IV, dataset 2a](https://www.bbci.de/competition/iv/download/) with A01T–A09T and A01E–A09E GDF files |
| `data/raw/ma_2022/` | [Ma et al. (2022), SHU motor imagery](https://doi.org/10.1038/s41597-022-01647-1) with session files and metadata |
| `results/validation/true_labels.zip` | [Published labels for dataset 2a](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip) for the later-session analysis |

## Reproduce the analysis

Open JupyterLab with the project environment and run notebooks 01–11 in order, or run the following in a working copy. The runner writes execution outputs into the notebooks. Keep those outputs local.

```sh
python experiments/run_notebooks.py 1 2 3 4 5 6 7 8 9 10 11
```

| Notebooks | Purpose |
| --- | --- |
| 01–02 | Verify recordings and set up the experimental design |
| 03–05 | Preprocess dataset 2a, fit the models and simulate degradation |
| 06–09 | Validate and process SHU, evaluate calibration and reproduce the historical degradation conditions |
| 10 | Summarise the original experiments and save tables and figures in `results/analysis/paper/` |
| 11 | Compare paired recovery methods, repeat perturbations and estimate uncertainty |

The historical SHU branches in 09 handle missing features differently. Use the matched control in 11 to evaluate the effect of replacement. The follow-up also compares classifiers receiving the same ridge reconstruction. See the [paired experiment guide](experiments/robustness/README.md) for the scripts and the [validation guide](experiments/validation/README.md) for the held-out day, additional network fits and CPU timings.

Recordings, trained models, generated results and manuscripts stay local. The small reference CSV under `reports/examiner_review/` contains aggregate contrasts used by the validation check. The audit scripts under `reports/research_paper/` support the reproducibility checks. Recreating the complete workflow requires the recordings, substantial disk space and time. Training results and timings may vary by device.
