# URLGuard-Net — Final verification report (before external evaluation)

*Verification carried out on 2026-12-04, using only the datasets and splits already in the project. The professor's
external dataset was **not** used, requested or expected. Every statement marked "verified" below comes from a check
that was actually executed; the command is given in §7. Nothing here was re-tuned on test data.*

**Summary.** All 27 runs (3 models × 3 split types × 3 seeds) are trained, evaluated and reloadable. Every reported
metric and confusion matrix was recomputed independently from the saved predictions and matched exactly. Every
threshold was confirmed to come from validation data. Every checkpoint reloads in a fresh process and reproduces its
saved test predictions (max |Δp| = 1.2 × 10⁻⁷). Re-training the domain seed-42 runs of A and B with the configured
seed gave **bit-identical** predictions, losses and thresholds; the RF matched to floating-point rounding. The
Streamlit app and both CLIs work end to end.

Five input-handling bugs in the app / CLI were found and fixed (§6.1; #5 during the 2026-12-05 live demo). None of them touched model weights, splits,
thresholds or results. Model B is **not** shown to be superior to Model A (§3.3).

---

## 1. Implemented architectures (verified)

| | A: `urlnet_baseline` | B: `urlnet_pwcnn` (variant under test) | C: `random_forest` |
|---|---|---|---|
| Input | URL normalised by `src/preprocessing/url_normalize.py` (same function in training and inference) | same as A | same normalisation, then 44 lexical features (`src/features/lexical.py`) |
| Char branch | char embedding 32 → Conv widths 3/4/5/6 × 256, ReLU, max-pool, dropout 0.5, FC → 512 | identical to A | — |
| Word branch | word embedding 32 **+ char-level word embedding = sum of the word's character embeddings** (URLNet emb_mode 5) → same conv stack → 512 | identical, except the char-level word embedding is a **per-word character CNN**: kernels 2/3/4 × 64, masked max-pool, Linear 192 → 32 | — |
| Head | concat 1024 → 512 → 256 → 128 → 2 (softmax) | identical | 300 trees; `max_features` and `min_samples_leaf` picked on **validation** PR-AUC (`grid_search_val.csv`) |
| Tokeniser | URLNet regex, delimit mode 1; L1 = L2 = 200, L3 = 20; rare words → `<UNKNOWN>`; vocabulary fitted on **train only** (D9) | identical | — |
| Training | Adam lr 1e-3, batch 128, ≤ 5 epochs, best epoch = minimum validation loss (D10), early-stopping patience | identical | fit on train; hyper-parameters chosen on validation |
| Parameters | 2.77 M (word vocabulary varies by split) | A + **24,800** in every run (= 3 conv layers 18,624 + Linear 6,176) | ~1.40 M tree nodes |

* Model A was checked line by line against the official URLNet code and paper during the research audit; documented
  deviations D1–D10 are listed in [`docs/METHODOLOGY.md`](../docs/METHODOLOGY.md). **Numerical parity with the
  TensorFlow original was not tested**, because TF 1.8 cannot be installed here.
* The A→B parameter difference of 24,800 matches the arithmetic in the table. The two models share all other code
  (`src/models/urlnet.py`, `build_urlnet`); only the `char_word_aggregator` setting differs.
* Architecture, tokeniser, feature-extraction, masking and shape tests are part of the pytest suite: **89 passed** on 2026-12-04; **90 passed** after the
  2026-12-05 interface update, which added an app test.

## 2. Training status (verified)

* **27 / 27 runs complete.** Each has `metrics.json`, validation and test predictions, `train_info.json`, a train log,
  ROC/PR/confusion figures, a checkpoint, `thresholds.json` and a frozen config copy in `models/configurations/`.
  RF runs also have `grid_search_val.csv` and `feature_importance.csv`; URLNet runs have `history.csv` and
  `train_steps.csv`.
* **Losses recorded (18 URLNet runs).** Per-epoch train and validation losses are in `history.csv`, all finite. In
  every run the saved best epoch equals the arg-min of validation loss, and equals the epoch stored inside `model.pt`.
  The RF has no epochs or loss curve (not applicable).
* **Epochs run** (max 5, early stopping on validation loss):

  | Split / seed | A: URLNet | B: per-word CNN |
  |---|---|---|
  | domain 13 / 42 / 2024 | 5 / 5 / 4 | 4 / 5 / 5 |
  | random 13 / 42 / 2024 | 5 / 5 / 4 | 5 / 5 / 4 |
  | temporal 13 / 42 / 2024 | 5 / 5 / 5 | 5 / **3** / 5 |

  B temporal seed 42 reached its best validation loss at epoch 1 and stopped at epoch 3. It is the weakest run
  (test ROC-AUC 0.946); this is reported, not re-run.
* **Training time per run (CPU):** RF 80–104 s; A 1,056–1,449 s; B 1,076–2,071 s.
* **Test predictions generated** for every run, on exactly the rows of the saved split files (§4).
* **Data integrity.** The SHA-256 of `data/processed/dataset.csv.gz` matches `manifest.json`. The split files under
  `data/splits/` were last modified on 2026-12-03 (18:55–18:56 IST), when they were created, and have not been modified
  since. Prediction ids and labels of every run match them (checked by `verify_runs.py`).

### 2.1 Reproducibility with the configured seeds (re-trained, executed)

Domain-split seed-42 runs of C, A and B were re-trained with the **same** configuration, split file and seed into a
separate output folder. The original weights and results were not touched.

| Run | Same test rows & order | max \|Δ P(malicious)\| | Test ROC-AUC original → re-run | Thresholds | Confusion matrix @ val-FPR 1% |
|---|---|---|---|---|---|
| C: RF | yes | 5.6 × 10⁻¹⁶ (float rounding) | 0.980190 → 0.980190 | identical (≤ 1e-16) | identical (TP 2110, FP 164, TN 12851, FN 667) |
| A: URLNet | yes | **0 (bit-identical)** | 0.986441 → 0.986441 | identical | identical (TP 2039, FP 113, TN 12902, FN 738) |
| B: per-word CNN | yes | **0 (bit-identical)** | 0.988420 → 0.988420 | identical | identical (TP 2298, FP 122, TN 12893, FN 479) |

For A and B the per-epoch train and validation losses of all 5 epochs were also identical to 5 decimals, and so was
the selected best epoch (A: epoch 5, val loss 0.13560; B: epoch 4, val loss 0.08945). The pipeline is
**deterministic for a given seed on this machine** (CPU, 4 torch threads). Only one seed of one split type was
re-trained (about 1 h 8 min of CPU time). The other 24 runs use the same code path and seeding but were not re-trained.
Bit-identity on different hardware or library versions is not guaranteed.

## 3. Evaluation results (verified)

### 3.1 Metric verification

For all 27 runs, and for every operating point (`val_fpr_0.01`, `val_fpr_0.001`, `val_max_f1`, `default_0.5`), these
values were recomputed with scikit-learn from `predictions_test.csv.gz` and matched the stored values to 1e-9: ROC-AUC,
PR-AUC (average precision), accuracy, precision, recall/TPR, F1, FPR and the full confusion matrix (TP/FP/TN/FN).
No mismatch was found.

### 3.2 Thresholds chosen on validation only

* Every threshold in every `thresholds.json` carries `selected_on: validation`.
* The FPR-target thresholds (`val_fpr_0.01`, `val_fpr_0.001`) were **re-derived from the validation predictions**
  and matched the stored values (≤ 1e-7). `val_max_f1` was checked for its `selected_on` tag only; it was not
  re-derived. `default_0.5` is fixed.
* No test data is used anywhere in threshold selection. The test set was used only for reporting.
* Thresholds stay frozen for external data. The app and `evaluate.py external` read them from `thresholds.json` and
  never re-tune them.

### 3.3 Results (internal test sets, mean ± std over 3 seeds)

Domain-disjoint split (the most relevant setting; no registered domain shared between train and test):

| Model | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | realised test FPR | Precision |
|---|---|---|---|---|---|
| C: Random Forest | 0.9715 ± 0.0077 | 0.9102 ± 0.0240 | 0.651 ± 0.104 | 1.00% ± 0.34 | 0.934 |
| A: URLNet | 0.9824 ± 0.0039 | 0.9271 ± 0.0095 | 0.682 ± 0.048 | 0.74% ± 0.15 | 0.952 |
| B: URLNet + per-word CNN | 0.9851 ± 0.0034 | 0.9283 ± 0.0086 | 0.738 ± 0.085 | 0.85% ± 0.09 | 0.949 |

Random- and temporal-split tables, the 0.1% FPR operating point, statistical tests and cost are in
[`model_comparison.md`](model_comparison.md). Per-run confusion matrices are in `reports/runs/<run_id>/metrics.json`
and `figures/`.

Per-run test ROC-AUC / PR-AUC (all 27 runs, recomputed and matching):

| Split | Seed | C: RF | A: URLNet | B: per-word CNN |
|---|---|---|---|---|
| domain | 13 | 0.9688 / 0.9048 | 0.9819 / 0.9306 | 0.9816 / 0.9295 |
| domain | 42 | 0.9802 / 0.9364 | 0.9864 / 0.9344 | 0.9884 / 0.9362 |
| domain | 2024 | 0.9656 / 0.8892 | 0.9787 / 0.9164 | 0.9851 / 0.9191 |
| random | 13 | 0.9869 / 0.9595 | 0.9954 / 0.9838 | 0.9963 / 0.9859 |
| random | 42 | 0.9870 / 0.9602 | 0.9933 / 0.9754 | 0.9961 / 0.9858 |
| random | 2024 | 0.9864 / 0.9551 | 0.9920 / 0.9659 | 0.9934 / 0.9737 |
| temporal | 13 | 0.9649 / 0.8675 | 0.9677 / 0.8573 | 0.9718 / 0.8809 |
| temporal | 42 | 0.9642 / 0.8653 | 0.9656 / 0.8507 | 0.9464 / 0.7880 |
| temporal | 2024 | 0.9631 / 0.8645 | 0.9664 / 0.8631 | 0.9691 / 0.8573 |

**Model B vs Model A.** B's mean is higher than A's on the random and domain splits, but the gains are of the same
size as seed-to-seed variation. No seed-level test reaches p < 0.05 within a split, and B is not better on the
temporal split. **B's superiority is not established**; see `model_comparison.md` §5 and §7.

## 4. Checkpoints and model loading (verified)

* **27 / 27 checkpoints present and loadable**: `models/checkpoints/<run_id>/model.pt` (URLNet) or `model.joblib`
  (RF), plus `thresholds.json`.
* Each URLNet checkpoint contains `state_dict`, the **vocabulary** (character and word maps), `model_cfg` and
  `tokenizer_cfg`, so no other file is needed to rebuild the model. Each RF checkpoint contains the fitted model, the
  feature-name list and its config.
* **Fresh-process consistency.** In a new Python process, every checkpoint was loaded with the public `Predictor`
  class and used to re-score its test URLs:
  * 2,000 sampled test URLs per run, and the full test set (15,792 URLs) for the three domain seed-42 runs.
  * Max |Δ P(malicious)| versus the saved evaluation predictions: **1.24 × 10⁻⁷** (float32 rounding). Label
    agreement at the val-FPR-1% threshold: **100%**. Thresholds match `thresholds.json`.
  * Raw (un-normalised) original URLs through the public `predict()` path: max |Δ| **1.17 × 10⁻⁷**. This confirms that
    inference applies the same normalisation and tokenisation as training.
* **Default ("deployed") models** are the 9 domain-split checkpoints (`deployment.split_type: domain` in
  `configs/experiment.yaml`). `predict.py` and `evaluate.py external` use all 9 by default (3 seeds per model). The
  Streamlit sidebar pre-selects the three seed-42 ones; any of the 27 can be selected.

## 5. Streamlit application (executed in a browser, `streamlit run app/streamlit_app.py`, Streamlit 1.68.0)

| Test | Input | Result |
|---|---|---|
| App start / model loading | default selection | C, A, B (domain seed 42) loaded; thresholds shown in sidebar = `thresholds.json` (val-FPR 1%: 0.6557 / 0.9587 / 0.8316) |
| Single URL, malicious (domain seed-42 test set) | `https://bradesco-app-redesign.vercel.app` | MALICIOUS by all three; P = 0.9943 / 0.9988 / 0.9959 (B equals its saved test prediction 0.9959) |
| Single URL, benign (domain seed-42 test set) | `https://www.pnevmomash.com/zapchasti/nomenklatura/1935-pruzhina.html` | benign by all three; P = 0.0108 / 0.0081 / 0.0006 |
| Single URL, homepage | `https://www.wikipedia.org/` | benign by all three; P = 0.106 / 0.0081 / 0.0142 |
| No scheme | `example.com` | `http://` prepended (notice shown). **RF: MALICIOUS 0.9615**; A 0.628, B 0.692 → benign. An example of the known homepage shortcut (§6.2) |
| Invalid text | `not a url at all` | scored as raw string with notice "did not pass URL validation (contains_whitespace)"; all benign |
| Invalid scheme | `javascript:alert(1)` | notice "host_without_dot" + scheme notice; RF MALICIOUS 0.69, A/B benign |
| Empty | (cleared) | nothing scored, no error |
| Whitespace only | `"   "` | **bug found**: was scored and RF said MALICIOUS 0.72. **Fixed**; now treated as empty (re-tested: nothing scored) |
| Batch CSV | 6-row CSV (`id,url`; malicious, benign, homepage, empty, invalid, quoted URL containing a comma) | all rows scored by all 3 models; quoted comma kept intact; new `url_valid` / `invalid_reason` columns and a notice "2 row(s) did not pass URL validation"; download button shown |
| Batch CSV, single `url` column | regression for the delimiter bug (§6.1) | covered by unit test `test_single_url_column_is_not_split_on_letters` (passes); not re-uploaded in the browser after the fix |
| Evaluate labelled CSV | 4-row CSV with `type` = phish / legit | URL and label columns auto-suggested; *Evaluate* stays disabled until every label value is mapped by the user; metrics table, confusion figures and download produced. (Output was moved out of `reports/external/` afterwards so it is not mistaken for external results.) |
| Operating-point switch | "Balanced (max F1)" | thresholds changed to 0.5695 / 0.8757 / 0.7557, identical to `thresholds.json` |
| Other checkpoints | added B temporal seed 2024 | loaded; threshold 0.5525 shown |
| Model comparison tab | — | comparison tables and figures rendered |
| Server log | whole session | no errors |

CLI equivalents were also executed on a synthetic 5-row CSV: `predict.py --url`, `predict.py --csv`,
`evaluate.py inspect` and `evaluate.py external` (explicit label map). All completed without errors.

## 6. Bugs and limitations

### 6.1 Bugs found and fixed in this stage (no effect on weights, splits, thresholds or reported results)

| # | Bug | Impact before fix | Fix |
|---|---|---|---|
| 1 | App CSV upload used `pd.read_csv(sep=None, engine="python")`. For a single-column file the sniffer picked the letter **`u`** as the delimiter, producing columns `Unnamed: 0`, `rl`. An empty file crashed the app. | A one-column URL file, the most common format, was mis-parsed in the Batch and Evaluate tabs; URLs containing "u" would have been split. | New shared reader `read_any_csv` (`src/data/sources/csv_import.py`): separator from the file extension; fallback only if the header itself contains `, ; \| tab`; BOM stripped; latin-1 fallback; clear error for empty files. Used by the app, `predict.py --csv` and dataset import. |
| 2 | `Predictor.predict([])` crashed for the RF. | Header-only upload or empty list → crash. | Returns an empty array. |
| 3 | Whitespace-only single-URL input was scored and could be shown as MALICIOUS. | A misleading verdict for an empty input. | Input is stripped; whitespace-only = empty. |
| 4 | Batch output (app and `predict.py --csv`) did not say which rows failed URL validation. | Invalid or empty rows got scores with no warning (the external evaluation already had these flags). | Adds `url_valid` and `invalid_reason` columns, plus a notice in the app. |
| 5 | *(found during the live demo, 2026-12-05)* In the Evaluate tab, if the label column has an unrecognised name (e.g. `demo_label`), the label selector defaulted to the **URL column**, so the app asked what each URL "means". | Confusing; nothing was guessed (Evaluate stayed disabled), but the user had to notice and change the column. | Defaults to the first column that is not the URL column; the user still confirms it and maps every value. |

Regression tests: `tests/test_csv_reading.py` (8 tests). Full suite: **89 passed** (90 after the 2026-12-05
interface update, which shows Model B's verdict as the app's final answer; display only, no model or threshold
changes).

### 6.2 Unresolved limitations (documented, not "fixed", because fixing them would mean retraining or changing data)

* **B's superiority over A is not established** (mixed results; differences within seed variance).
* **Homepage shortcut.** Bare homepages are 3.9% of benign but 36.8% of malicious training URLs. At val-FPR 1% the
  RF flags 21% of benign homepages on the domain split; seen live in the app (`http://example.com` → RF MALICIOUS 0.96).
  Expect a higher FPR on a benign set rich in homepages.
* **Trailing-slash artefact (found during the live demo).** A bare homepage typed *without* a trailing slash
  (`https://www.google.com`) looks like phishing to the models, because in the training data that form is 0.08% of
  benign URLs but 8.31% of malicious URLs. Common Crawl always stores `host/`; PhishTank often stores `host`. Measured
  with the deployed seed-42 models:

  | URL | C: RF | A: URLNet | B: per-word CNN |
  |---|---|---|---|
  | `https://www.google.com` → with `/` | **0.901 MAL** → 0.353 | 0.820 → 0.541 | 0.741 → 0.300 |
  | `https://www.wikipedia.org` → with `/` | **0.775 MAL** → 0.106 | 0.148 → 0.008 | 0.069 → 0.014 |
  | `https://www.microsoft.com` → with `/` | **0.741 MAL** → 0.186 | 0.718 → 0.326 | 0.267 → 0.059 |

  The RF flags all three popular homepages as malicious when the slash is missing. A and B call them benign, but
  with high scores. This is a data-collection artefact, a sharper form of the homepage shortcut. It was **not**
  corrected: adding a slash at inference would change the preprocessing the models were trained and evaluated with,
  and would amount to tuning after seeing results. It matters for the external dataset if its benign URLs are
  written without trailing slashes.
* **Invalid or empty strings still receive scores** (by design they are flagged, never dropped), and those scores mean
  nothing. For example, the empty string gets P = 0.88 from B seed 42.
* **Label provenance.** Benign = Common Crawl, assumed and not verified; malicious = PhishTank phishing only. Source
  artefacts are possible.
* **Clustered false positives** (one domain = 25–31% of URLNet FPs) and **campaign/kit overlap** across the domain split.
* The **0.1% FPR operating point** is statistically fragile (~13 expected FPs). The auto-generated
  `reports/tables/comparison_summary.md` labels it "(reliable)" by the mechanical ≥ 10-FP rule, while
  `model_comparison.md` treats it as indicative only.
* **Timing figures** were measured under load (`python evaluate.py runs` on an idle machine re-measures them).
* **TF parity of Model A untested**; aggregator ablation not run; 3 seeds only; CPU-only, 5 epochs.
* Thresholds drift under temporal shift (URLNet test FPR 1.3–1.7% at the 1% target). The same may happen on the
  external dataset.

## 7. Exact commands

All commands are run from the project root (PowerShell, Python env with `requirements.txt`).

```powershell
# test suite
python -m pytest -q

# verification of all 27 saved runs: artifacts, losses, checkpoints, ids/labels vs splits, all metrics + confusion matrices, val-only thresholds
python scripts/verify/verify_runs.py

# fresh-process reload of every checkpoint vs saved predictions
python scripts/verify/verify_reload.py

# reproducibility re-train (domain seed 42; writes only to smoke_outputs/reproduce_check/) and comparison
python train.py --experiment configs/reproduce_check.yaml --models random_forest urlnet_baseline urlnet_pwcnn --split-types domain --seeds 42 --no-compare
python scripts/verify/compare_rerun.py smoke_outputs/reproduce_check/ random_forest__domain__seed42 urlnet_baseline__domain__seed42 urlnet_pwcnn__domain__seed42

# app
streamlit run app/streamlit_app.py

# CLI prediction
python predict.py --url "https://example.com/login"
python predict.py --csv my_urls.csv --url-column url --out predictions.csv

# external evaluation (for the professor's dataset, once supplied): inspect first, then map labels explicitly
python evaluate.py inspect --csv <file.csv>
python evaluate.py external --csv <file.csv> --url-column <col> --label-column <col> --label-map "<value>=malicious,<value>=benign" --out reports/external/<name>

# full pipeline (already completed; resumes without retraining finished runs)
python train.py --skip-existing
python evaluate.py compare
```

The reproducibility re-train in §2.1 was executed with an equivalent config whose `output_root` pointed to a temporary
folder; `configs/reproduce_check.yaml` is the same check with a project-local output folder.

## 8. Readiness for external evaluation

**The project is ready for evaluation on the professor's independent dataset, within the limits stated in §6.2.**

What this confirmation covers (all executed):

* All three models are implemented as documented, trained on all 27 configurations, and saved with everything needed
  to reload them. That includes the weights, the vocabulary and the tokeniser/feature configuration.
* Every reported internal-test metric and confusion matrix is correct. Every threshold was chosen on validation data.
* Saved checkpoints reproduce the evaluation in a fresh process, and re-training reproduces the saved runs exactly
  for the configured seed.
* The app and the CLI tools for prediction and labelled external evaluation work end to end. They take thresholds
  only from the frozen validation-selected files, and require the user to state the meaning of every label value.

Protocol for the external dataset (nothing in the models changes):

1. Put the file in `data/external_test/` (never read by training).
2. `python evaluate.py inspect --csv <file>` to see the columns and label values.
3. `python evaluate.py external ... --label-map "<value>=malicious,<value>=benign"`. This uses the frozen domain-split
   checkpoints and their validation thresholds; nothing is re-tuned.
4. Report the results alongside the limitations in §6.2. In particular, the FPR may be higher than on the internal
   test set if the external benign URLs include many bare homepages or come from a different source than Common
   Crawl.

What it does **not** cover: performance on the external data, which is unknown until it is evaluated; the internal
results are expected to be optimistic. It also does not cover a claim that Model B beats Model A, which these
experiments do not support.
