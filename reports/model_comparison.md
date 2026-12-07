# URLGuard-Net — Model comparison report

*Written by hand from the actual outputs of the completed experiment (27 runs, finished 2026-12-04 02:07).
Source tables: [`tables/comparison_summary.md`](tables/comparison_summary.md), [`tables/all_runs.csv`](tables/all_runs.csv),
[`tables/paired_bootstrap_tests.csv`](tables/paired_bootstrap_tests.csv). Every number below can be traced to those files.*

*Revised 2026-12-04 after a research audit: wording that over-stated Model B, speculative explanations and missing
limitations were corrected (§3, §5, §6, §7, §8). No experimental number was changed. Audit figures added in §5 and §8
were computed read-only from the saved predictions, splits and dataset.*

> All results are on **internal** test splits of our PhishTank + Common Crawl dataset. They are **not** results on the
> professor's external dataset (not yet provided / not yet evaluated), and they should be expected to be optimistic
> relative to an independent dataset (see §8).

## 1. What was run

| | Model | Description |
|---|---|---|
| A | `urlnet_baseline` | PyTorch re-implementation of URLNet (Le et al., 2018), original hyperparameters; deviations D1–D9 in [METHODOLOGY](../docs/METHODOLOGY.md). **Not our contribution.** |
| B | `urlnet_pwcnn` | **Proposed variant (hypothesis under test)**: URLNet whose character-level word embedding is a per-word character CNN (kernels 2/3/4 × 64, masked max-pool) instead of an order-free sum. +24,800 parameters. |
| C | `random_forest` | 300-tree Random Forest on 44 lexical features (hyperparameters picked on validation PR-AUC). |

* 3 models × 3 split types (random, domain-disjoint, temporal) × 3 seeds = **27 runs, all completed and evaluated.**
* Dataset: 105,886 URLs (19,043 malicious / 86,843 assumed-benign); splits 70/15/15 (~74k / ~15.8k / ~15.8k).
* Random and domain splits are re-drawn per seed. The **temporal split is a single fixed split** (train up to
  2026-04-13, validation up to 2026-11-08, test after); its seeds vary only model initialisation / data order —
  this is why the Random Forest's temporal std is tiny.
* Thresholds for every operating point were chosen **on the validation split only**; test sets were used once, for reporting.
* Validation benign counts are 12,125–13,053, so the FPR = 0.1% operating point rests on ≥ 12 expected false
  positives and passes the project's reliability rule (≥ 10). It is still statistically fragile (see §4) and is
  therefore reported as indicative only and **not used to rank the models**.

## 2. Headline results (internal test set, mean ± std over 3 seeds)

"TPR @ val-FPR 1%" = detection rate on test using the threshold that gave FPR ≤ 1% on validation; the realised test FPR
is reported next to it because it does **not** stay exactly at 1% on new data. No value is highlighted as a "winner":
the A–B differences are of the same size as the seed-to-seed standard deviations (see §5).

### Domain-disjoint split (no registered domain shared between train and test) — the most relevant setting

| Model | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR there | Precision there |
|---|---|---|---|---|---|
| C: Random Forest | 0.9715 ± 0.0077 | 0.9102 ± 0.0240 | 0.651 ± 0.104 | 1.00% ± 0.34 | 0.934 |
| A: URLNet | 0.9824 ± 0.0039 | 0.9271 ± 0.0095 | 0.682 ± 0.048 | 0.74% ± 0.15 | 0.952 |
| B: URLNet + per-word char-CNN | 0.9851 ± 0.0034 | 0.9283 ± 0.0086 | 0.738 ± 0.085 | 0.85% ± 0.09 | 0.949 |

### Random split (≈80% of test registered domains also appear in train → optimistic)

| Model | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR there | Precision there |
|---|---|---|---|---|---|
| C: Random Forest | 0.9868 ± 0.0003 | 0.9582 ± 0.0028 | 0.817 ± 0.018 | 1.05% ± 0.24 | 0.945 |
| A: URLNet | 0.9936 ± 0.0017 | 0.9750 ± 0.0090 | 0.879 ± 0.025 | 1.00% ± 0.09 | 0.951 |
| B: URLNet + per-word char-CNN | 0.9953 ± 0.0016 | 0.9818 ± 0.0070 | 0.904 ± 0.043 | 1.00% ± 0.15 | 0.952 |

### Temporal split (train on older URLs, test on newer)

| Model | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR there | Precision there |
|---|---|---|---|---|---|
| C: Random Forest | 0.9641 ± 0.0009 | 0.8658 ± 0.0016 | 0.553 ± 0.004 | 0.79% ± 0.00 | 0.931 |
| A: URLNet | 0.9666 ± 0.0011 | 0.8570 ± 0.0062 | 0.554 ± 0.032 | 1.44% ± 0.16 | 0.881 |
| B: URLNet + per-word char-CNN | 0.9624 ± 0.0139 | 0.8421 ± 0.0483 | 0.545 ± 0.103 | 1.68% ± 0.07 | 0.859 |

On the temporal split both URLNet models **overshoot the 1% FPR target on test** (1.27–1.74% across seeds) while the
Random Forest stays under it (0.78–0.79%). Their apparently equal TPR is therefore bought with ~2× the false positives.

## 3. Comparison at matched test FPR (analysis only)

Because realised test FPRs differ between models, the table below reads each model's **test ROC curve at exactly the
same FPR**. This uses the test labels to place the threshold, so it is **not a deployable operating point** — it is
only a fair like-for-like comparison of ranking quality at low FPR.

| Split | Model | TPR @ test FPR = 1% | TPR @ test FPR = 0.1% |
|---|---|---|---|
| domain | C: RF | 0.662 ± 0.070 | 0.348 ± 0.107 |
| domain | A: URLNet | 0.737 ± 0.023 | 0.183 ± 0.122 |
| domain | B: per-word CNN | 0.762 ± 0.072 | 0.144 ± 0.217 |
| random | C: RF | 0.807 ± 0.028 | 0.593 ± 0.050 |
| random | A: URLNet | 0.878 ± 0.034 | 0.614 ± 0.160 |
| random | B: per-word CNN | 0.903 ± 0.036 | 0.710 ± 0.111 |
| temporal | C: RF | 0.571 ± 0.003 | 0.286 ± 0.017 |
| temporal | A: URLNet | 0.488 ± 0.013 | 0.201 ± 0.028 |
| temporal | B: per-word CNN | 0.441 ± 0.098 | 0.177 ± 0.024 |

Readings:
* At FPR = 1%, B has the highest *mean* TPR on the random split (higher than A in all 3 seeds) and on the domain split,
  where it is higher than A in only 2 of 3 seeds (seed 13: B 0.690 vs A 0.728) and the mean gap (+0.025) is smaller than
  its seed-to-seed spread. On the temporal split **the Random Forest is best and B is worst** on average.
* At FPR = 0.1% on the domain split the Random Forest has the highest mean; both URLNet models collapse on some seeds
  (e.g. B domain seed 2024: 0.008; A domain seed 42: 0.089). With ~13 false positives per test set and false positives
  concentrated on a few domains (§8, measured at the 1% threshold), these values are too unstable to rank models.
  Why the URLNet models collapse there was not investigated.

## 4. Very low FPR operating point (val-selected FPR = 0.1%)

| Split | C: RF TPR (test FPR) | A: URLNet TPR (test FPR) | B: per-word CNN TPR (test FPR) |
|---|---|---|---|
| domain | 0.382 ± 0.158 (0.19%) | 0.233 ± 0.120 (0.12%) | 0.320 ± 0.277 (0.19%) |
| random | 0.593 ± 0.022 (0.10%) | 0.707 ± 0.051 (0.18%) | 0.726 ± 0.101 (0.11%) |
| temporal | 0.259 ± 0.013 (0.08%) | 0.218 ± 0.053 (0.12%) | 0.209 ± 0.032 (0.18%) |

* Detection at FPR = 0.1% is **low** (< 0.5) for every model on the domain and temporal splits; the pipeline flags
  these with a low-detection warning rather than presenting the low FPR as a success.
* Extreme case: B on domain seed 13 detects only **0.2%** of malicious URLs at this operating point (TPR 0.0018).
* Realised test FPRs at this point range 0.00%–0.30%, i.e. up to 3× the target — with ~13k benign test URLs a 0.1%
  FPR is only ~13 false positives, so it is very noisy. Treat these numbers as indicative only.

## 5. Statistical tests: B vs A (paired bootstrap on the test set, 1,000 resamples, 95% CI)

| Split | Seed | ΔROC-AUC (B − A) [95% CI] | ΔTPR @ val-FPR 1% [95% CI] | ΔFPR there |
|---|---|---|---|---|
| domain | 13 | −0.0003 [−0.0016, 0.0009] | +0.017 [0.000, 0.033] | **+0.28 pp** (sig.) |
| domain | 42 | +0.0020 [0.0007, 0.0032] | +0.093 [0.077, 0.108] | +0.07 pp (n.s.) |
| domain | 2024 | +0.0064 [0.0049, 0.0080] | +0.059 [0.046, 0.073] | −0.02 pp (n.s.) |
| random | 13 | +0.0009 [0.0004, 0.0015] | +0.029 [0.020, 0.038] | **+0.22 pp** (sig.) |
| random | 42 | +0.0028 [0.0021, 0.0035] | +0.050 [0.041, 0.060] | +0.02 pp (n.s.) |
| random | 2024 | +0.0013 [0.0005, 0.0022] | −0.004 [−0.014, 0.007] | −0.24 pp (sig.) |
| temporal | 13 | +0.0040 [0.0020, 0.0061] | +0.099 [0.081, 0.117] | +0.14 pp (n.s.) |
| temporal | 42 | −0.0191 [−0.0221, −0.0164] | −0.081 [−0.100, −0.062] | **+0.47 pp** (sig.) |
| temporal | 2024 | +0.0028 [0.0003, 0.0051] | −0.044 [−0.061, −0.027] | +0.11 pp (n.s.) |

* ROC-AUC: B > A significantly in 7/9 runs, A > B significantly in 1/9 (temporal seed 42), no difference in 1/9.
* TPR @ val-FPR 1%: B higher in 6/9, lower in 2/9 (both temporal), no difference in 1/9. In two of the cases where B
  detected more (domain 13, random 13) it also used significantly more FPR budget, and in random 2024 significantly
  less, so part of these differences is operating-point placement rather than ranking quality.
* **Caveat:** these CIs resample the test set for a *fixed* pair of trained models. They do not include training
  variance, which is of the same order as the A–B differences, so they must **not** be read as evidence that B is
  better in general.
* **Seed-level tests (each seed = one independent training run, B − A):**

  | Split | ΔROC-AUC mean | B > A | paired t p (df=2) | ΔTPR @ val-FPR 1% mean | B > A | p |
  |---|---|---|---|---|---|---|
  | random | +0.0017 | 3/3 | 0.095 | +0.025 | 2/3 | 0.25 |
  | domain | +0.0027 | 2/3 | 0.30 | +0.056 | 3/3 | 0.13 |
  | temporal | −0.0041 | 2/3 | 0.64 | −0.009 | 1/3 | 0.89 |

  Pooling the 6 random + domain pairs, B > A in 5/6 for ROC-AUC, PR-AUC and TPR @ val-FPR 1% (sign test p = 0.11;
  one-sided Wilcoxon p = 0.031, uncorrected for the several metrics tested). At matched test FPR = 1% the pooled gain
  is +0.025 (Wilcoxon p = 0.078); at matched FPR = 0.1% B > A in only 3/6. **No improvement of B over A is
  statistically established at the seed level.**
* **Practical size, if real (domain split, val-FPR 1%):** B misses ~565 fewer malicious URLs per 10,000 than A
  (2,617 vs 3,181 missed) at ~11 more false positives per 10,000 benign URLs (85 vs 74). Random split: ~251 fewer
  misses per 10,000 at an equal FPR.
* Random Forest vs URLNet (A or B): the deep models have significantly higher ROC-AUC on the random and domain splits in
  every seed; on temporal, A vs RF is not significant in any seed, and B vs RF is significantly better in seeds 13 and
  2024 (+0.007, +0.006) but significantly worse in seed 42 (−0.018). In temporal PR-AUC the RF's point estimate is above A's
  in all three seeds (significant only in seed 42).

## 6. Cost (CPU: Intel i5-1135G7, 4 threads, no GPU)

| Model | Parameters | Checkpoint | Train time / run | Batch inference | Single-URL latency |
|---|---|---|---|---|---|
| C: Random Forest | ~1.40 M tree nodes | 30.5 MB | ~1.5 min | 0.33 ms/URL | 34 ms |
| A: URLNet | 2.77 M | 11.1 MB | ~22 min | 2.60 ms/URL | 9.3 ms |
| B: per-word CNN | 2.80 M (+24,800) | 11.2 MB | ~29 min | 2.64 ms/URL | 15.0 ms |

Parameter counts vary slightly between splits because the word vocabulary is fitted on each training set; the A→B
difference is always 24,800. **Timing numbers were measured while the machine was also training other models and
syncing files (OneDrive)**; they are useful for relative comparison only. `python evaluate.py runs` on an idle
machine re-measures them. Model B took ~30% more training time than A in these runs; its higher single-URL latency
(15.0 vs 9.3 ms) was measured under load and is **not confirmed** until re-measured on an idle machine.

## 7. Verdict on the proposed model (B)

**Mixed / inconclusive.** The hypothesis that a per-word character CNN (keeping local character order inside each
word) improves URLNet is **not established** by this experiment:

* ~ On the random and domain-disjoint splits B's *mean* is higher than A's in ROC-AUC (+0.0017 and +0.0027), PR-AUC
  and TPR at FPR 1% (+2.5 and +5.6 pp), and B beats A in 5 of 6 seed pairs. But the gains are within seed-to-seed
  variation, B is worse than A on domain seed 13 in ROC-AUC, and no seed-level test reaches p < 0.05 within a split
  (§5). The per-seed bootstrap intervals do not account for training variance and do not establish a general gain.
* ✘ On the temporal split B is not better: mean ROC-AUC 0.9624 vs 0.9666, its TPR at the 1% operating point is lower in
  2 of 3 seeds (per-seed bootstrap intervals exclude 0), and one seed (42) early-stopped at epoch 1 with ROC-AUC 0.946. B's detection rate is less
  stable than A's (larger seed-to-seed std of TPR @ val-FPR 1% on every split), even though its ROC-AUC std is similar.
* ✘ At the extreme low-FPR end (0.1%) on unseen domains neither URLNet variant is reliable (TPR 0.002–0.51 across
  seeds). The Random Forest's mean is higher there, but these values are too unstable to rank the models.
* The differences are of the same order as seed-to-seed variation; 3 seeds are not enough to claim a robust gain.
* B's apparent gain on the domain split is **not** explained by phishing-campaign overlap between train and test:
  on malicious test URLs whose path was never seen in training, B's detection rate (0.741, mean of 3 seeds) is higher
  than on those with a seen path (0.712), whereas A and the RF do better on seen paths (§8).

A fair one-sentence summary: *"On our data, replacing URLNet's summed character-level word embedding with a per-word
character CNN gave small average gains on random and domain-disjoint splits that are not statistically established
with three seeds, no gain under temporal shift, and ~30% extra training cost."*

## 8. Limitations

* **Labels.** Benign = Common Crawl URLs *assumed* benign (unverified); malicious = PhishTank verified phishing only (no
  malware, spam or scam URLs). The two classes come from different collection processes, so part of what every model
  learns may be source artefacts (e.g. URL shapes typical of crawlers vs. phishing kits). Scores on an independent,
  consistently-labelled dataset may be considerably lower.
* **Homepage shortcut (largest external-validity risk).** Bare homepage URLs (empty path, no query) are 3.9% of the
  benign Common Crawl sample but 36.8% of the PhishTank URLs (`www.` prefix: 38.6% vs 7.3%; URL path length alone
  separates the classes with AUC 0.825). The models learned this: at the val-FPR-1% threshold the FPR on benign
  homepages is 21.4% (RF), 4.7% (A) and 6.3% (B) on the domain split and 17–23% for all models on the random split,
  versus 0.5–0.7% on other benign URLs. On a benign population with many homepages (e.g. top-site lists) the FPR can be
  far higher than reported here.
* **Clustered false positives.** At val-FPR 1%, a single benign domain (workplace.com, long random `ref=` tokens)
  accounts for 25–31% of the URLNet false positives on domain seeds 42 and 2024, and the top-5 domains for 47–67%.
  Test FPRs and their Wilson intervals (which assume independent URLs) are therefore less precise than they look.
* **Campaign overlap across the domain split.** Registered domains are disjoint (verified independently: 0 shared URLs,
  hostnames or registered domains in all three domain splits), but phishing campaigns are not: 0.3–0.55% of test rows
  share a near-duplicate key with training rows (e.g. `allegrolokalnie.pl-<digits>.shop`), and 11.6–13.0% of malicious
  test URLs have a non-trivial path+query identical to a training phishing URL (reused kits). This inflates RF and A
  slightly (TPR on seen vs unseen paths: RF 0.753 vs 0.642, A 0.748 vs 0.676).
* **Label-informed cleaning.** 31 benign rows whose hostname also hosted a verified phish were removed before
  splitting, so no hostname carries both labels (15 registered domains, e.g. blogspot.com, google.com, github.io, still do).
* **Label noise is plausible but unmeasured.** Among the 86,843 Common Crawl "benign" URLs, ~1.1% contain lure words
  (login, verify, account, …), ~0.55% are on free hosting / site builders and ~1.2% contain gambling, adult, pharma, loan
  or crypto terms. No blocklist check was done (URLs were not sent to external services), so the actual noise rate is
  unknown. The highest-scored benign test URLs are mostly legitimate sub-domains, i.e. shortcut errors rather than
  label errors.
* **Optimistic random split.** ~80% of test registered domains (70% of hostnames) appear in training; the domain split
  is the better estimate of generalisation.
* **Temporal split** is a single split (one time cut), so it measures one drift episode; its seeds only vary training.
  Benign timestamps are the dates of six Common Crawl crawls while malicious timestamps are PhishTank submission
  times, so the time windows are confounded with crawl membership.
* **Model A fidelity.** The architecture and hyperparameters were checked line by line against the official code, but
  numerical parity with the TensorFlow original was never tested (TF 1.8 is not installable here).
* **Novelty not established.** Character-CNN word representations are well known in NLP; no literature search was
  done to check whether this specific URLNet variant has been published.
* **Threshold drift.** Validation-selected thresholds do not hold their FPR on shifted data (temporal: 1.3–1.7% instead
  of 1% for the URLNet models). Any deployment needs periodic recalibration on fresh benign traffic.
* **Low-FPR statistics.** ~13k benign test URLs give ~13 expected false positives at FPR 0.1% → wide confidence
  intervals (Wilson CIs are in each run's `metrics.json`).
* **Lexical-only.** None of the models sees page content, redirects, hosting, certificates or reputation; URL-only
  classifiers are evadable by adversaries who mimic benign URL structure.
* **Exploratory aggregator ablation (mean, max, sum+CNN, biGRU) was not run** (skipped to save ~2 h of CPU time); the
  code supports it (`scripts/run_ablation_and_reeval.ps1`).
* **Compute.** CPU-only training restricted the experiment to the original 5 epochs and 3 seeds; no hyperparameter
  tuning was done for A or B (only for the RF), which slightly favours neither model but limits the strength of conclusions.

## 9. Future work

1. More seeds (≥ 5–10) or repeated domain splits to separate model differences from training variance.
2. Evaluate on the professor's external dataset (frozen models and thresholds) and on other independent sources
   (e.g. OpenPhish, URLhaus, Tranco/curated benign lists) to test for source artefacts.
3. Run the aggregator ablation and a small, validation-only hyperparameter search for B (filters, kernel sizes, dropout).
4. Model selection on a low-FPR criterion (e.g. partial AUC at FPR ≤ 1%) instead of validation loss, which may fix the
   epoch-1 early stop seen in B temporal seed 42.
5. Probability calibration and threshold recalibration under drift; an ensemble of RF + URLNet, whose errors differ
   (RF is stronger at FPR 0.1% on unseen domains and under temporal drift).
6. GPU training to make larger datasets and more seeds feasible.
7. Remove the homepage shortcut: add benign homepage / short URLs (e.g. from a top-sites list) and report FPR
   separately for homepage and non-homepage URLs. Any such change must be decided before looking at the professor's
   external results.
8. Campaign-aware splits (group by near-duplicate key and by shared phishing-kit path as well as by registered domain).
9. A literature search for prior work on character-CNN word representations inside URLNet-style models.

## 10. Reproduce

```powershell
python train.py --skip-existing        # all 27 runs (resumes; ~8 h on a 4-core CPU without GPU)
python evaluate.py compare             # rebuild tables/figures in reports/tables and reports/figures
python evaluate.py runs                # optional: re-evaluate all runs (clean timings on an idle machine)
```

Per-run details (loss curves, confusion matrices, ROC/PR, threshold curves, predictions) are in `reports/runs/<run_id>/`.
Cross-model ROC/PR overlays (seed 13) and bar charts are in `reports/figures/`.
