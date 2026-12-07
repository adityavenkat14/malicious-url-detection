# Methodology and architecture

This document describes what was implemented, how it relates to the original URLNet work, and the
experimental protocol. Results are in `reports/model_comparison.md` (written from the actual run
outputs); dataset details are in `docs/DATASETS.md`.

## 1. Reference study (Phase 1)

**Sources inspected**

* Paper: Le, Pham, Sahoo, Hoi — *URLNet* (arXiv:1802.03162). The PDF was downloaded and its text
  extracted; sections 3 (model) and 4 (experiments) were read.
* Code: `https://github.com/Antimalweb/URLNet` (master branch zip). Files read: `TextCNN.py`,
  `utils.py`, `train.py`, `test.py` (vocabulary handling), `auc.py`, `demo.sh`, `README.md`, `LICENSE`.
* To pin down the word tokenizer, the TF 1.8 source of `tf.contrib.learn.preprocessing`
  (`text.py`, `categorical_vocabulary.py`) was also read.

**Findings**

| Aspect | Paper / official code |
|---|---|
| Framework | TensorFlow 1.8, tflearn 0.3, numpy 1.14, Python 3.6 (`tf.contrib`, `tf.placeholder`) — **not runnable** on Python 3.12 / TF 2.x, hence a PyTorch re-implementation |
| Licence | Apache-2.0 |
| Char branch | URL chars truncated/padded to L1=200, embedding k=32, Conv widths {3,4,5,6} × 256 filters, ReLU, max-pool over time, dropout 0.5, FC 1024→512 |
| Word tokens | `tf.contrib` regex `[A-Z]{2,}(?![a-z])\|[A-Z][a-z]+(?=[A-Z])\|['\w\-]+`; with `delimit_mode=1` every special character between words is a token; L2=200 |
| Rare words | words with frequency ≤ 1 in the training data (length > 1) → `<UNKNOWN>`; words longer than 18 chars (`<w>` > 20) → `<UNKNOWN>` |
| Char-level word embedding | chars of `"<"+word+">"` truncated to L3=20, embedded (k=32, separate matrix), **summed** (mask on padding) |
| Word representation | `word_emb + sum(char_emb)` (mode 5) |
| Head | concat(512, 512) → FC512-ReLU → FC256-ReLU → FC128-ReLU → FC2, softmax cross-entropy |
| Init | embeddings U(−1,1); conv truncated-normal σ=0.1, bias 0.1; FC Xavier, bias 0.1 |
| Training | Adam lr 1e-3, batch 128, 5 epochs, L2 λ=0, checkpoint at best dev loss |
| Data (paper) | 15M VirusTotal URLs, time-ordered: first 60% → train (5M), last 40% → test (10M); ~6% malicious; domains capped at <5%; URLs flagged by 1–4 blacklists discarded |
| Metrics (paper) | ROC-AUC and TPR at FPR ∈ {10⁻⁴, 10⁻³, 10⁻², 10⁻¹} read from the test ROC |

Paper vs. code discrepancies noted: Figure 2 of the paper shows ReLU after the per-branch FC
layers and “4 FC layers”; the official code uses a *linear* per-branch projection and three hidden
FC layers + output. We follow the **code** (configurable: `branch_activation: relu`).

## 2. Model A — URLNet baseline (re-implementation)

`src/models/urlnet.py::URLNet` with `aggregator="sum"`, `word_combine="add"`, `emb_mode=5`.
All five embedding modes of the paper are supported (`emb_mode` 1–5) for ablations.

**Deviations from the original (applied identically to Model B):**

| # | Deviation | Why |
|---|---|---|
| D1 | PyTorch instead of TF 1.8 | original stack not installable on Python 3.12 |
| D2 | Padding id 0 has a zero, frozen embedding and a separate id 1 = unknown | original reused id 0 (a trainable vector) for both padding and unseen characters |
| D3 | Masked max-pooling (windows that lie entirely in padding are ignored) + dynamic padding + length-bucketed ("sortish") batches | CPU-only hardware: fixed 200-length padding made training ~7× slower. With masking the output is independent of padding length (unit-tested). `masked_pooling: false` restores fixed 200/200/20 padding |
| D4 | Vocabulary ids assigned in sorted order | original used Python `set` order (non-deterministic) |
| D5 | Class-weighted cross-entropy (inverse frequency) | class imbalance handling required by this project |
| D6 | Early stopping (patience 2 epochs on validation loss) + ReduceLROnPlateau (×0.5) | project requirement; max epochs kept at 5 |
| D7 | Validation = a real 15% hold-out (original default `dev_pct=0.001`) | thresholds must be chosen on a sizeable validation set |
| D8 | Data: PhishTank + Common Crawl instead of VirusTotal | VirusTotal corpus is not public |
| D9 | Word and character vocabularies are fitted on the **training split only** | the original `train.py` (lines 80–93) builds them from all URLs, including the test URLs, before splitting; fitting on train only avoids that transductive leakage |
| D10 | Best checkpoint chosen once per epoch on validation loss | the original evaluated the dev set and saved the best checkpoint every 500 steps |

Not verified: numerical parity with the TensorFlow original (TF 1.8 cannot be installed here); the
architecture and preprocessing were checked line by line against `TextCNN.py`, `train.py` and `utils.py`.

## 3. Model B — proposed: per-word character CNN

**Hypothesis.** URLNet builds the character-level word embedding as an order-free *sum* of the
characters of a word, so `"paypal"`, `"lapyap"` and `"aappyl"` receive the same character
component. Phishing URLs often rely on small *ordered* edits (`paypa1`, `rn` for `m`,
`-login`, `secure-`, digit/letter swaps). A small CNN over the characters of each word keeps local
character n-gram order and may produce more informative word representations, especially for rare
and unseen words (which share the single `<UNKNOWN>` word embedding).

**Architecture.** Identical to Model A except the aggregator:

```
for each word w (as "<"+w+">", ≤ 20 chars):
    E = CharEmb(w)                                  (|w|+2) × 32
    h_k = maxpool_t ReLU(Conv1d_k(E)),  k ∈ {2,3,4}, 64 filters each   (masked over padding)
    e_cw(w) = Linear(192 → 32)([h_2; h_3; h_4])
word representation = WordEmb(w) + e_cw(w)          (same "add" combination as URLNet)
```

Everything else — character branch, word-level CNN, head, tokenizer, training protocol, seeds,
splits and thresholds — is shared with Model A, so a difference in results can be attributed to
the aggregator. Additional parameters: 24,800 (Model A: 2,759,298 → Model B: 2,784,098, +0.9%;
counts for the domain/seed-13 vocabulary).

**Modularity / ablations.** `model.aggregator` ∈ {`sum` (A), `mean`, `max`, `cnn` (B), `sum_cnn`,
`bigru`} and `model.word_combine` ∈ {`add`, `concat`, `gate`}. Example:

```
python train.py --models urlnet_pwcnn --split-types domain --seeds 42 --set model.aggregator=bigru --tag agg_bigru
```

This is treated as a hypothesis to test, not as a novel contribution: per-word character CNNs for
word representations are well known in NLP (e.g. character-aware language models), and their use
inside URLNet must be validated empirically here.

## 4. Model C — Random Forest on lexical features

`src/features/lexical.py` computes 44 features from the URL string only (no network lookups):
lengths (URL, hostname, registered domain, TLD, path, query, fragment); counts of `.`, `-`, `_`,
`/`, digits, letters, upper-case, special characters, `@ ? = & % ~`; digit and special-character
ratios; hostname dots/hyphens/digits; number of sub-domains (labels left of the eTLD+1, Public
Suffix List snapshot bundled with `tldextract`, so offline and reproducible); IP host (IPv4/IPv6,
integer and hex encodings); explicit port; user-info; HTTPS; punycode; known URL shortener; path
depth; query parameter count; `//` after the scheme; file extension; token statistics; Shannon
entropy of the URL and hostname; suspicious keywords (generic lure words only — brand names were
deliberately excluded to limit dataset shortcuts).

Trees need no scaling; missing values cannot occur (every feature is defined for every string).
`class_weight="balanced_subsample"`, 300 trees; `max_features` ∈ {sqrt, 0.3} × `min_samples_leaf`
∈ {1, 3} are selected by **validation** PR-AUC.

## 5. Data splits

* **Random**: stratified; rows sharing a *near-duplicate key* (lower-cased, scheme/`www`/query/
  fragment/trailing slash removed, digit runs → `0`) are kept in the same split.
* **Domain-disjoint**: stratified group split on the registered domain (eTLD+1); no registered
  domain occurs in more than one of train/val/test (verified in `data/splits/*.report.json`, and re-verified
  independently during the audit, also under private-suffix grouping such as `user.github.io`). Phishing
  *campaigns* can still span registered domains: 0.3–0.55% of test rows share a near-duplicate key with training
  rows and 11.6–13.0% of malicious test URLs reuse a training phishing path+query (see the comparison report, §8).
* **Temporal**: earliest 70% / next 15% / latest 15% by timestamp, created only if both classes
  have ≥95% timestamp coverage and every window keeps both classes. Malicious timestamps are
  PhishTank submission times and benign ones are Common Crawl fetch dates — different events —
  so temporal results are indicative only.
* Fractions 70/15/15; seeds {13, 42, 2024}. For the random and domain splits the seed changes both
  the split and the model initialisation; for the temporal split only the initialisation.
* Leakage statistics (exact URL, near-duplicate key, hostname, registered domain overlap with
  train) are written for every split.

## 6. Thresholds and low-FPR operating points

Score = P(malicious). Thresholds are chosen **only on the validation split**:

* `val_fpr_0.01` / `val_fpr_0.001`: the lowest threshold whose validation FPR ≤ target, i.e. the
  maximum validation TPR under the FPR budget (ties are resolved so the budget is never exceeded).
* `val_max_f1`: threshold maximising validation F1.
* `default_0.5`: the argmax/softmax default of the original code.

An FPR target is marked *reliable* only if `#benign validation URLs × target ≥ 10` expected false
positives. This is a minimum, not a guarantee: at FPR = 0.1% (~13 expected false positives) the realised
test FPR varied between 0 and 3× the target and false positives clustered on a few domains, so the 0.1%
point is reported as indicative only and is not used to rank models. Every operating point is reported with its **test** TPR (detection rate), FPR (with
95% Wilson intervals), precision, recall and F1; a warning is raised when the test TPR drops
below 0.5 so that a low FPR obtained by flagging almost nothing cannot be mistaken for success.
The paper-style TPR@FPR values read from the *test* ROC are reported separately and labelled as
threshold-free summaries, not deployable operating points.

## 7. Comparison and significance

For each split type and seed, A, B and C are evaluated on identical test rows. Tables report
mean ± std over seeds. A paired bootstrap (1,000 resamples of the test set) gives 95% intervals for
ΔROC-AUC, ΔPR-AUC and ΔTPR/ΔFPR at the validation-selected 1% FPR threshold. With three seeds,
seed-to-seed variation must be considered together with the bootstrap intervals; a claimed
improvement requires a consistent sign across seeds and split types. The bootstrap intervals are
conditional on the trained models (they exclude training variance); seed-level paired tests are
therefore also reported. Outcome: this criterion was **not** met for Model B (see the comparison report).

## 8. External (professor) test set

`evaluate.py external` loads checkpoints and their stored validation thresholds, scores every row
of the CSV in its original order, and computes metrics only if labels are supplied with an
unambiguous or explicitly stated mapping. Nothing is trained, tuned or re-thresholded on that file.
It also reports how many external URLs / registered domains already occur in the project dataset.
