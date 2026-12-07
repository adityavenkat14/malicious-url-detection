# URLGuard-Net — Evaluating a Per-Word Character-CNN Variant of URLNet for Malicious URL Detection

Research project comparing three malicious-URL classifiers under one reproducible pipeline.
The proposed URLNet variant (Model B) was tested as a hypothesis; the outcome is **mixed and not
statistically established** (small average gains on random and domain-disjoint splits, losses on the
temporal split) — see [reports/model_comparison.md](reports/model_comparison.md).

| | Model | What it is |
|---|---|---|
| **A** | `urlnet_baseline` | PyTorch re-implementation of **URLNet** (Le et al., 2018; [paper](https://arxiv.org/abs/1802.03162), [official code](https://github.com/Antimalweb/URLNet), Apache-2.0). Not our contribution — see [NOTICE.md](NOTICE.md). |
| **B** | `urlnet_pwcnn` | **Proposed variant under evaluation**: URLNet whose character-level word embedding is built by a per-word character CNN (keeps local character order) instead of an order-free sum. |
| **C** | `random_forest` | Random Forest on 44 lexical URL features. |

Data: PhishTank (verified phishing) + a Common Crawl URL sample (assumed benign — *unverified*),
with random, domain-disjoint and temporal splits, three seeds, validation-only threshold
selection at low false-positive rates, and a Streamlit app.

* Methodology & architecture: [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
* Datasets, licences, label limitations: [docs/DATASETS.md](docs/DATASETS.md)
* **Results**: [reports/model_comparison.md](reports/model_comparison.md) (written from the
  actual runs) and the auto-generated [reports/tables/comparison_summary.md](reports/tables/comparison_summary.md)
* **Verification** (metrics recomputed, checkpoints reloaded, reproducibility, app tests):
  [reports/verification_report.md](reports/verification_report.md)

> ⚠️ Predictions are not a guarantee that a URL is safe. See "Limitations".

## Project layout

```
malicious-url-detection/
├── app/streamlit_app.py           Streamlit UI (single URL, CSV batch, labelled evaluation, comparisons); the final
│                                  answer comes from deployment.main_model (Model B), the others are shown for comparison
├── configs/                       data.yaml, experiment.yaml, models/{urlnet_baseline,urlnet_pwcnn,random_forest}.yaml,
│                                  smoke_*.yaml / quickcheck_experiment.yaml (pipeline checks only)
├── data/
│   ├── raw/{phishtank,commoncrawl,custom}/   downloaded sources + .meta.json (sha256, date, parameters)
│   ├── processed/                 dataset.csv.gz, manifest.json, lexical_features.csv.gz (cache)
│   ├── splits/                    <type>_seed<seed>.csv + .report.json (counts, leakage)
│   ├── external_test/             put the professor's CSV here (never read by training)
│   └── samples/                   SYNTHETIC smoke-test sample (not real data)
├── demo/                          synthetic demo CSVs, DEMO_GUIDE.md, demo outputs (functional demo only, not research data)
├── docs/                          METHODOLOGY.md, DATASETS.md
├── models/
│   ├── checkpoints/<run_id>/      model.pt | model.joblib, thresholds.json (validation-selected)
│   └── configurations/<run_id>.yaml   fully resolved config of each run
├── reports/
│   ├── runs/<run_id>/             train.log, history.csv, metrics.json, predictions, figures/
│   ├── tables/                    all_runs.csv, comparison_summary.{csv,md}, paired_bootstrap_tests.csv, split_summary.csv
│   ├── figures/                   cross-model ROC/PR overlays, bar charts
│   ├── external/                  external-dataset evaluations
│   ├── model_comparison.md        written report
│   └── verification_report.md     final verification before external evaluation
├── scripts/                       run_dl_experiments.ps1 (sequential resumable A/B runs), summarize_runs.py, benchmark_speed.py,
│                                  verify/{verify_runs,verify_reload,compare_rerun}.py (read-only verification)
├── src/
│   ├── data/            sources (phishtank, commoncrawl, csv_import), build_dataset, splits, smoke_sample
│   ├── preprocessing/   url_normalize, tokenization (URLNet tokenizer + vocab)
│   ├── features/        lexical (RF features)
│   ├── models/          urlnet (A + B + aggregator ablations)
│   ├── training/        train_dl, train_rf, torch_data
│   ├── evaluation/      metrics, evaluate_run, compare, plots
│   └── inference/       predictor, external, registry
├── tests/                         pytest suite (90 tests)
├── prepare_data.py  train.py  evaluate.py  predict.py
└── requirements.txt  NOTICE.md  .gitignore
```

`run_id = <model>__<split_type>__seed<seed>`, e.g. `urlnet_pwcnn__domain__seed42`.

## Installation

Python 3.12 (tested on 3.12.1, Windows 11, CPU only; a CUDA GPU is used automatically if present).

```powershell
cd malicious-url-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

(For GPU training install the matching CUDA build of PyTorch from pytorch.org first.)

## Running

All commands run from the project root.

```powershell
python -m pytest                                    # 1. tests
python prepare_data.py smoke                        # 2. smoke: build+split the SYNTHETIC sample
python train.py --experiment configs/smoke_experiment.yaml   #    smoke: train/eval all models (outputs: smoke_outputs/)
python prepare_data.py all                          # 3. download PhishTank + Common Crawl, build, split
python train.py                                     # 4. full experiment: 3 models x {random, domain, temporal} x 3 seeds
python evaluate.py compare                          # 5. rebuild comparison tables/figures
streamlit run app/streamlit_app.py                  # 6. app
```

Useful variations:

```powershell
python train.py --models urlnet_pwcnn --split-types domain --seeds 42        # one run
python train.py --models urlnet_pwcnn --split-types domain --seeds 42 --set model.aggregator=bigru --tag agg_bigru   # ablation
python train.py --skip-existing                                               # resume an interrupted experiment
python prepare_data.py build --set cleaning.max_urls_per_domain_per_label=500 # change a data setting
python predict.py --url "http://example.com/login" --models urlnet_pwcnn__domain__seed42
python predict.py --csv urls.csv --url-column url --out predictions.csv       # default: deployed models
```

Every important setting lives in `configs/` (YAML) and can be overridden with `--set key.sub=value`.

**Compute note.** On the development laptop (Intel i5-1135G7, 4 cores, no GPU) one epoch of
URLNet over ~74k training URLs takes several minutes; the full experiment takes hours. Training
uses dynamic padding with masked pooling and length-bucketed batches to make CPU training
feasible (documented as deviation D3 in the methodology).

### Data access

* PhishTank: downloaded automatically. If it ever requires a key, set `PHISHTANK_APP_KEY` or put a
  manually downloaded `online-valid.csv(.gz)` in `data/raw/phishtank/`.
* Common Crawl: public, no key. The sampler reads small byte ranges of the public index.
* More labelled CSVs: add an entry under `sources.custom_csv` in `configs/data.yaml` with an
  **explicit** `label_map`, then `python prepare_data.py build split`.

## Evaluating the professor's test dataset

1. Copy the file to `data/external_test/` (e.g. `data/external_test/professor_test.csv`).
2. Inspect it (columns, detected URL/label columns, label values):

   ```powershell
   python evaluate.py inspect --csv data/external_test/professor_test.csv
   ```

3. Run it. Labels given as unambiguous words (phishing / benign, malicious / legitimate, …) are
   mapped automatically; numeric codes (0/1, -1/+1) **must** be stated explicitly:

   ```powershell
   python evaluate.py external --csv data/external_test/professor_test.csv --url-column url --label-column label --label-map "1=malicious,0=benign"
   ```

   Without `--label-column`, predictions are produced but **no correctness or FPR can be
   measured**. By default all three models trained on the domain-disjoint split (3 seeds each) are
   applied; choose others with `--models`.

Outputs in `reports/external/<file name>/`: `predictions.csv` (all original rows and columns, in
the original order, plus normalised URL, validity flags, per-model probabilities and predictions
at each operating point), `summary.json` (label mapping, per-model metrics, overlap with our
dataset), `metrics_table.csv`, confusion matrices and ROC/PR figures.
Thresholds always come from each checkpoint's `thresholds.json` (chosen on our validation data);
the external file is never used for training, tuning or threshold selection.

## Operating points

`val_fpr_0.01` (default), `val_fpr_0.001`, `val_max_f1`, `default_0.5` — see
[docs/METHODOLOGY.md §6](docs/METHODOLOGY.md). Each is reported with its detection rate (TPR).

## Limitations (summary)

* Benign labels are an **assumption** (Common Crawl ≠ verified benign); malicious = PhishTank
  phishing only. Benign and malicious URLs come from different collection processes, so models may
  partly learn source artefacts. Scores on an independent dataset may be much lower.
* **Homepage shortcut.** Only 3.9% of the benign (Common Crawl) URLs are bare homepages versus 36.8%
  of the phishing URLs, and all models learned this: at the 1%-FPR threshold their FPR on benign
  homepages is 5–23% instead of ~0.5–0.7% on other benign URLs. Benign sets dominated by homepages
  (e.g. top-site lists) can therefore produce far higher FPRs than reported here.
* Lexical URL-only models can be evaded and cannot see page content, redirects or hosting data.
* Low-FPR estimates have wide confidence intervals; FPR = 0.1% rests on ~13k benign validation URLs,
  and false positives cluster on a few domains, so the 0.1% point is indicative only and is not used
  to rank models.
* Three seeds give only a rough estimate of training variance.
* See [reports/model_comparison.md](reports/model_comparison.md) for result-specific limitations
  and future work.
