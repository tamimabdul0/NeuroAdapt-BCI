# NeuroAdapt-BCI

Research prototype for cross-person cognitive workload decoding using functional near-infrared spectroscopy (fNIRS).

**Status:** initial classical ML baseline, retrospective supervised calibration, and synthetic smoke test. No real-subject results yet. Not a clinical or diagnostic system.

## Research question
Can a fixed amount of labeled calibration improve four-class n-back task decoding for participants excluded from model training?

## Quick start (macOS/Linux; Python 3.10–3.12 recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m neuroadapt.train --synthetic --out results/smoke
```

Synthetic data only verifies implementation. Do not report its accuracy as neuroscience evidence.

## Real data experiment

1. Open the [Tufts fNIRS2MW dataset](https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html). Download the **30-second sliding-window** CSVs, using one CSV per participant and the official recommended cohort. Extract them into `data/tufts/`.
2. Run:

```bash
python -m neuroadapt.train --data data/tufts --calibration 2 --out results/tufts_v1
```

3. Inspect `run.json`, `summary.csv`, `per_subject.csv`, `paired_accuracy.png`, and the confusion matrices. Retain dataset release and participant eligibility records locally. The loader expects 150 or 156 rows per window and eight documented sensor columns; actual files have not yet been tested. Verify chronological chunk indices and the window stride before relying on the purge.

## Evaluation design

- Leave-one-participant-out; no held-out participant enters source-model fitting or normalization.
- Fixed per-window features: mean, standard deviation, slope and mean absolute successive difference on each of eight channels.
- Majority-class control, logistic regression, and weighted refitting with two labeled, separated windows per class by default.
- Both learned models evaluate identical held-out windows. A 50-chunk exclusion around calibration windows guards against direct overlap at the documented 0.6-second stride. Whole-session preprocessing may still introduce temporal dependence. This is retrospective, class-stratified calibration, not a prospective deployment protocol; it uses labels to select calibration windows.
- Report subject-level balanced accuracy, macro F1, paired differences and exploratory participant bootstrap intervals. Fold training sets overlap, so bootstrap intervals are descriptive, not definitive statistical inference. Skipped subjects are explicitly reported; exclusion may bias results.
- Four task labels are proxies for workload, not direct measurements of thoughts or emotions. fNIRS signals may include systemic physiology and motion artifacts.

## Next experiments

1. Replicate the published official partition benchmark and verify preprocessing/eligibility.
2. Add a temporal CNN and validation-only hyperparameter tuning.
3. Compare calibration budgets, random vs chronological selection, channel removal, and artifact robustness. Use a locked test cohort for final comparisons.
4. Add an offline replay demo with measured inference latency and calibrated uncertainty. Distinguish 30-second acquisition time and hemodynamic delay from model inference time.

## References
Huang, Z., Wang, L., Blaney, G., et al. (2021). The Tufts fNIRS Mental Workload Dataset & Benchmark for Brain-Computer Interfaces that Generalize. NeurIPS Datasets and Benchmarks. https://openreview.net/forum?id=QzNHE7QHhut

Dataset: https://tufts-hci-lab.github.io/code_and_datasets/fNIRS2MW.html (CC BY 4.0). Original benchmark code: https://github.com/tufts-ml/fNIRS-mental-workload-classifiers

This implementation is a separate exploratory baseline, not a reproduction of the published partition or evidence of novelty.
