# Classifying genetic variants (MSK Redefining Cancer Treatment)

A leakage-free, tested, classical-ML pipeline (v2) for the Kaggle competition
[MSK – Redefining Cancer Treatment](https://www.kaggle.com/c/msk-redefining-cancer-treatment): given a **genetic
variant** (Gene, Variation) and the clinical literature text that discusses it, predict which of **9 anonymised
classes** it belongs to (multi-class log-loss is the competition metric).

v2 rebuilds the original notebook as an installable package (`src/cancer_variants/`) with out-of-fold response coding,
train-only feature fitting, text-grouped cross-validation, a single test evaluation, calibration and ranking metrics,
unit tests and CI.
Started from the AppliedAI course case study "Personalized Cancer Diagnosis" ([appliedaicourse.com](https://www.appliedaicourse.com/), links in the original's cells 60/79), kept unchanged in
[`notebooks_original/CancerDiagnosis.ipynb`](notebooks_original/CancerDiagnosis.ipynb).

## What it is / what it is not

| It is | It is not |
|---|---|
| A reproducible text + categorical classifier comparison (NB, k-NN, logistic regression, linear SVM, random forests, stacking, voting) on the MSK *training* files | A cancer **diagnosis** or tumour/benign model, or a clinically validated tool |
| Leakage-free by construction (every encoder/vectoriser is fitted inside the training folds) and tested on synthetic data | Evaluated on the real data in this version: **v2 results on the Kaggle data are not measured yet** (see [Results](#results)) |
| A CLI (`python -m cancer_variants.run`) + a notebook driver (`cancer_variants_v2.ipynb`, committed without outputs) | A Kaggle submission pipeline (the competition's test files are not used) |

## Quick start

All commands below except the real-data run were run in this repository (Linux, Python 3.14.4, versions from
`requirements.txt`); the real-data run could not be executed because the Kaggle files were not available.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt      # exact pins (need Python >= 3.12)
pip install --no-deps -e .               # or: pip install -e ".[dev]" for bounded ranges (Python >= 3.10)

pytest -q                                # unit + end-to-end tests on synthetic data, no download needed
ruff check . && ruff format --check .

# End-to-end smoke run on a synthetic stand-in (NOT the real data; numbers are meaningless)
python -m cancer_variants.run --synthetic 300 --quick --out-dir /tmp/cv2-smoke --plots

# Real run, after downloading the Kaggle files into data/ (see "Data")
python -m cancer_variants.run --data-dir data --out-dir results/v2 --plots --cache-dir /tmp/cv2-cache
```

Each run writes `metrics.json` (configuration, library versions, data/duplicate summary, baselines, per-model grid
results and cross-validated metrics, the selected model's single test evaluation, NB top features) and, with
`--plots`, `test_reliability.png` and `test_confusion_matrices.png`. `results/` and `data/` are git-ignored.

Useful options: `--models nb,lr_balanced,stacking` (default: all nine), `--nested` (nested CV for unbiased CV metrics),
`--text-features tfidf`, `--ngram-max 2`, `--top-k-text 1000`, `--calibration sigmoid|isotonic|none`,
`--no-group-by-text`, `--n-jobs`, `--cache-dir` (reuses fitted feature transformers across a grid). Run
`python -m cancer_variants.run --help` for all of them.

## Data

The data is **not** in this repository (Kaggle competition data; check the competition rules before redistributing).

1. Accept the rules on the [competition page](https://www.kaggle.com/c/msk-redefining-cancer-treatment/data) and
   download the stage-1 training files `training_variants.zip` and `training_text.zip` (the original notebook,
   cell 3, names these two files), e.g. with the Kaggle CLI:
   `kaggle competitions download -c msk-redefining-cancer-treatment -p data/`
   `TODO(you): confirm the current layout of the Kaggle archive (outer zip vs. the two inner zips).`
2. Unzip (or leave zipped) so that these paths exist:

   | Expected path | Format |
   |---|---|
   | `data/training_variants` (or `.csv` / `.zip`) | CSV, header `ID,Gene,Variation,Class` |
   | `data/training_text` (or `.zip`) | header line `ID,Text`, then one `ID\|\|text` record per line |

`--data-dir` can point anywhere; the notebook uses `data/` or `$CANCER_DATA_DIR`. Rows whose text is empty/`null`
(the original notebook found 5, cell 35) get `Gene + " " + Variation` as text, as in the original (cell 38).

## Method (v2)

1. **Load and clean**: parse `ID||text` on the first separator; lowercase, keep alphanumerics, drop stop words
   (scikit-learn's English list instead of NLTK's, so no corpus download — the vocabulary therefore differs from the
   original's).
2. **Group duplicates**: each row gets a hash of its cleaned article text. The original's saved output already shows
   rows 1 and 2 starting with the same article (cell 32); all splits below keep a text group on one side.
3. **Split once**: stratified, text-grouped 80 % development / 20 % test (seeded). The test split is scored **once**,
   for the model with the best cross-validated log-loss (plus the class-prior baseline).
4. **Tune on the development split**: `GridSearchCV` (neg. log-loss) over stratified, text-grouped K folds (default 5)
   for every model, with the original notebook's hyper-parameter grids. Features live inside the pipeline, so
   vocabularies, scalers and response-coding tables are re-learned in every fold. Calibration
   (`CalibratedClassifierCV`, sigmoid by default as in the original) also uses grouped folds.
5. **Report**: out-of-fold metrics per model (selection-biased unless `--nested`), the single test evaluation, and
   baselines.

Features: one-hot Gene and Variation (`OneHotEncoder`; the original tokenised them with `CountVectorizer`) + bag of
words (`CountVectorizer(min_df=3)` + column L2 scaling fitted on train), or 27 response-coded features (9 Gene + 9
Variation + 9 Text) computed **out-of-fold** for training rows with the original's smoothing
`(n_vk + 10α) / (n_v + 90α)`.

Metrics: multi-class log-loss, class-prior and uniform baselines, OvR macro ROC-AUC, macro/micro PR-AUC, per-class
precision/recall/F1 and OvR AUCs, balanced accuracy, macro-F1, multi-class Brier score, top-label ECE with a
reliability table/diagram, and confusion / precision (columns sum to 1) / recall (rows sum to 1) matrices.

## What was wrong in the original notebook, and what changed

| Original (cells) | Problem | v2 fix | Test |
|---|---|---|---|
| `time.clock()` (35), `sklearn.cross_validation` and `sklearn.metrics.classification` (25), `Series.sortlevel` (46), `get_feature_names` (66, 94, 103, 108), `loss='log'` (70 …), `max_features='auto'` (176), `log_loss(eps=)`, mlxtend | Cannot run on current Python / scikit-learn / pandas although the kernel metadata says Python 3.9.5 | Current APIs; versions pinned in `requirements.txt` | whole suite |
| Response coding (52, 61, 80, 93–97) | Training rows encoded with their own labels (target leakage); `get_gv_fea_dict` ignored its `df` argument | `OutOfFoldTargetEncoder`, `OutOfFoldTextResponseEncoder` | `tests/test_encoders.py` |
| `normalize(..., axis=0)` (98) | Fitted separately on train, CV and test | `ColumnL2Normalizer` fitted on train | `tests/test_encoders.py` |
| Single random split without seed (42); test log-loss printed for every model | High-variance selection; test reused | Grouped stratified K-fold CV; one test evaluation | `tests/test_run_smoke.py` |
| Duplicate articles (32) | Same paper can be in train and test | Text-grouped splits everywhere | `tests/test_splits.py`, `tests/test_encoders.py` |
| mlxtend stacking (184) | Meta-learner trained on in-sample base predictions; untuned bases (SVM α = 1, NB α = 0.001) | `sklearn` `StackingClassifier` (out-of-fold) with tuned bases, CV-tuned meta `C` | `tests/test_models.py` |
| Voting (188) | NB member named `'rf'` | Members `lr`, `svm`, `nb` | `tests/test_models.py` |
| `clf.fit` before `CalibratedClassifierCV` (all model cells) | Redundant fit (calibration refits clones) | Removed | – |
| NB importance (120, 122) | `argsort(-abs(coef_))` on log-probabilities ranks the least probable features first | Rank by class log-probability differences | `tests/test_interpret.py` |
| `plot_confusion_matrix` (49) | Comments for the precision/recall normalisation swapped; NaN for never-predicted classes | Correct docstring; zero instead of NaN | `tests/test_evaluation.py` |
| `data_text[column][index] = string` (34) | Chained assignment: a silent no-op under pandas Copy-on-Write | Returns a new column | `tests/test_text.py` |
| Imports (25) | SMOTE, TfidfVectorizer, GridSearchCV, TSNE, TruncatedSVD, SVC, GaussianNB, OneVsRestClassifier, … unused | Not carried over | ruff (F401) |
| Baseline (50) | Only random probability vectors (2.537 / 2.502) | Class-prior baseline (entropy of class shares) and ln 9 | `tests/test_evaluation.py` |

A note on the saved NB-importance output: although the code ranks the least probable features first, the saved
outputs of cells 120/122 list class-7-typical words (`kinase`, `activating`, `constitutively`, …), which does not match
the code as written — consistent with the outputs having been produced by a different code version (every code cell
has `execution_count = null`).

## Results

**v2 on the Kaggle data: not measured.** The data was not available in the session that produced v2, so no real-data
numbers exist yet. `TODO(you):` run `python -m cancer_variants.run --data-dir data --out-dir results/v2 --plots` and
add the CV table and the single test result here, with the command, commit hash and `metrics.json` location.

**Class-prior baseline:** 1.832 nats — the entropy of the original training split's class shares (cell 46: 17.090,
13.606, 2.684, 20.669, 7.298, 8.286, 28.672, 0.565, 1.130 % for classes 1–9); asserted in
`tests/test_evaluation.py`. A uniform predictor scores ln 9 = 2.197.

**Saved outputs of the original course notebook** (not reproducible in its declared environment; leakage present;
one unseeded 2,124 / 532 / 665 split of 3,321 rows, cell 44; log-loss):

| Model (original cells) | Features | Train | CV | Test |
|---|---|---|---|---|
| Random probabilities (50) | – | – | 2.537 | 2.502 |
| Multinomial NB, α = 0.1 (116) | one-hot | 0.903 | 1.351 | 1.278 |
| k-NN, k = 15 (125) | response-coded (leaky) | 0.706 | 1.100 | 1.091 |
| LR balanced, α = 1e-3 (135) | one-hot | 0.615 | 1.217 | 1.105 |
| LR, α = 1e-3 (146) | one-hot | 0.626 | 1.252 | 1.131 |
| Linear SVM balanced, α = 0.01 (155) | one-hot | 0.763 | 1.244 | 1.154 |
| Random forest, 1000 trees, depth 10 (165) | one-hot | 0.710 | 1.175 | 1.163 |
| Random forest, 100 trees, depth 5 (174) | response-coded (leaky) | 0.061 | 1.418 | 1.381 |
| Stacking, mlxtend, meta C = 0.1 (186) | one-hot | 0.676 | 1.224 | 1.156 |
| Soft voting (188) | one-hot | 0.941 | 1.284 | 1.223 |

These numbers are not comparable to v2 (different split protocol, text grouping, stop words, Gene/Variation encoding
and leakage fixes); they are kept only as the historical record.

## The original "Assignments"

The course notebook ends with four assignments (cells 189–190) that were **not attempted** there. v2 supports the first
three as options; their results are **not measured** here.

| Assignment | v2 option |
|---|---|
| 1. TF-IDF instead of counts for all models | `--text-features tfidf` |
| 2. Only the top 1,000 words by tf-idf value | `--text-features tfidf --top-k-text 1000` (ranked by summed training tf-idf, not term frequency) |
| 3. Logistic regression with unigram + bigram counts | `--models lr_balanced,lr --ngram-max 2` |
| 4. Feature engineering to reach CV/test log-loss < 1.0 | not attempted |

## Repository layout

```
src/cancer_variants/   data.py (loading, synthetic data) · text.py · splits.py · encoders.py · features.py
                       models.py · evaluation.py · interpret.py · plots.py · run.py (CLI)
tests/                 unit tests + end-to-end smoke tests (synthetic data only)
cancer_variants_v2.ipynb   notebook driver, committed without outputs
notebooks_original/    the original AppliedAI case-study notebook, unchanged
```

## Requirements

Python ≥ 3.10 with `numpy`, `pandas`, `scipy`, `scikit-learn` (≥ 1.4), `matplotlib` (ranges in `pyproject.toml`).
Exact versions used for the tests in this repo: `requirements.txt` (numpy 2.5.4, pandas 3.1.0, scipy 1.18.1,
scikit-learn 1.9.1, matplotlib 3.11.2; dev: pytest 9.2.0, ruff 0.17.3). CI runs lint + tests on Python 3.10 (bounded
ranges) and 3.12 (exact pins).

## Limitations

- No v2 numbers on the real data yet; runtime on the full data is not measured (the full grids with sigmoid
  calibration refit every pipeline many times — use `--cache-dir`, `--n-jobs`, or a subset of `--models`).
- Duplicate grouping matches identical cleaned texts only; near-duplicates (the same paper with small differences) are
  not grouped.
- CV metrics are selection-biased unless `--nested` is used; with only 19 class-8 and 37 class-9 rows in the whole
  dataset (train + CV + test counts of cell 46), per-class metrics and calibration for those classes are very noisy.
- Variation strings mix concrete mutations and categories; v2 does not engineer variant features.
- The stacking model nests three levels of cross-validation (outer, stacking, calibration). On very small datasets
  the rarest class can reach the innermost fold with a single row, which scikit-learn rejects; keep
  `--synthetic` at 200+ rows (the generator then guarantees at least 20 rows per class).
- This is a retrospective benchmark on one curated dataset; it says nothing about clinical utility.

## License and credits

The new code (package, tests, notebook driver, CI) is under the MIT License (`LICENSE`).
`notebooks_original/CancerDiagnosis.ipynb` derives from AppliedAI course material; its original content is **not**
relicensed by this LICENSE.
Credits: AppliedAI course case study (problem framing, original notebook structure and code); data by Memorial Sloan
Kettering Cancer Center via the Kaggle competition. `TODO(you):` state which parts of the original notebook, if any,
you modified yourself.
