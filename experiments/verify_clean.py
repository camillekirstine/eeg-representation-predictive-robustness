"""Rebuild in an empty directory or compare an existing isolated rebuild with the paper run."""
from pathlib import Path
import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def rebuild():
    work = Path(tempfile.mkdtemp(prefix="eeg-verification-")).resolve()
    print("Working directory", work, flush=True)
    for folder in ("src", "tests", "experiments", "notebooks", "data/raw"):
        shutil.copytree(ROOT / folder, work / folder,
                        ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints", ".DS_Store"))
    shutil.copy2(ROOT / "pyproject.toml", work)
    audit = Path("reports/research_paper")
    (work / audit).mkdir(parents=True)
    for name in ("audit.py", "check_imputation.py"):
        shutil.copy2(ROOT / audit / name, work / audit)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (work/"src", work))),
               MPLCONFIGDIR=str(work/".mpl-cache"))
    def run(*args):
        subprocess.run([sys.executable, *args], cwd=work, env=env, check=True)
    run("experiments/run_notebooks.py", *map(str, range(1, 12)))
    run("-m", "pytest", "-q")
    run(audit / "audit.py")
    run(audit / "check_imputation.py")
    run("experiments/robustness/check_noise.py")
    run("experiments/paper_figures.py")
    return work


def compare(work, output):
    if work.resolve() == ROOT:
        raise ValueError("Provide a separate rebuild directory")
    records = []
    def check(path, n, detail, good):
        records.append([path, n, detail, "PASS" if good else "DIFFERENT"])
    for name in ("bci", "shu", "transfer"):
        path = Path(f"results/robustness_v2/{name}_predictions.npz")
        with np.load(ROOT/path) as ref, np.load(work/path) as replica:
            assert set(replica.files) == set(ref.files)
            differences = sum(np.count_nonzero(ref[k] != replica[k]) for k in ref.files)
            check(path, sum(ref[k].size for k in ref.files), f"{differences} differing array elements incl. identifiers", differences == 0)
    files = ["tables/bci_combined_model_comparison.csv", "tables/bci_all_degradation_results.csv",
             "shu/tables/shu_calibration_paired_improvements.csv"]
    files += ["shu/metrics/shu_" + suffix + ".csv" for suffix in (
        "classical_clean_predictions", "eegnet_test_predictions", "classical_channel_loss_per_mask",
        "classical_combined_degradation_per_mask", "classical_additive_noise_results",
        "eegnet_additive_noise_results", "eegnet_channel_degradation_per_mask", "eegnet_combined_degradation_per_mask")]
    files += ["robustness_v2/"+p.name for p in sorted((ROOT/"results/robustness_v2").glob("*.csv"))]
    files += ["analysis/paper/tables/"+p.name for p in sorted((ROOT/"results/analysis/paper/tables").glob("*.csv")) if p.stem!="cost"]
    for file in files:
        path = Path("results")/file
        a, b = [pd.read_csv(x/path) for x in (ROOT, work)]
        skip = [k for k in a if "time" in k.lower()]
        try:
            pd.testing.assert_frame_equal(a.drop(columns=skip), b.drop(columns=skip), rtol=1e-8, atol=1e-10)
            check(path, len(a), "ordered rows excluding timings", True)
        except AssertionError as e:
            check(path, len(a), str(e).splitlines()[0], False)
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("w", newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["record","rows_or_elements","comparison","status"])
        writer.writerows(records)
    failed = [r for r in records if r[-1] != "PASS"]
    print(len(records), "comparisons,", len(failed), "differences", failed)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="Reuse a finished isolated run")
    parser.add_argument("--output", type=Path, help="Output CSV, by default in isolated directory")
    args=parser.parse_args()
    work=args.compare or rebuild()
    compare(work, args.output or work/"comparison.csv")
