# Attribution

## URLNet (Model A is a re-implementation of this work)

* Paper: Hung Le, Quang Pham, Doyen Sahoo, Steven C. H. Hoi. *URLNet: Learning a URL Representation with
  Deep Learning for Malicious URL Detection.* arXiv:1802.03162 (2018). https://arxiv.org/abs/1802.03162
* Official code: https://github.com/Antimalweb/URLNet — licensed under the **Apache License 2.0**.

No file from the official repository is copied into this project. The official code targets
TensorFlow 1.8 / tflearn 0.3 / Python 3.6 and does not run on the Python 3.12 + PyTorch environment
used here, so the following parts were **re-implemented in PyTorch/Python, following the
official code's logic** (Apache-2.0 permits derivative works with attribution):

| This project | Derived from (official repo) |
|---|---|
| `src/preprocessing/tokenization.py` — word regex, special-characters-as-words, rare-word `<UNKNOWN>` rule, `<word>` character lists, length limits | `utils.py` (`get_words`, `ngram_id_x`, `char_id_x`), `train.py`, and the TF 1.8 `tf.contrib.learn` tokenizer regex |
| `src/models/urlnet.py` — `URLNet` with `aggregator="sum"`, `word_combine="add"` (embedding mode 5) and its initialisation | `TextCNN.py` |
| Default hyper-parameters in `configs/models/urlnet_baseline.yaml` | `train.py` argument defaults / README |

The URLNet architecture, its tokenisation scheme and its hyper-parameters are the work of the
original authors and are **not** a contribution of this project.

## Our additions

The per-word character-CNN aggregator (`CharWordAggregator` modes other than `sum`, used by
Model B), the data pipeline, splits, evaluation, Random Forest baseline and app were written for
this project. Model B is a proposed modification under evaluation, not an established result.

## Data

See `docs/DATASETS.md` for the licence notes of PhishTank and Common Crawl.
