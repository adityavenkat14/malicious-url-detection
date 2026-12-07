"""URLNet character / word tokenisation and vocabularies (PyTorch-independent).

Re-implementation of the preprocessing in the official URLNet repository
(https://github.com/Antimalweb/URLNet, Apache-2.0, ``utils.py``/``train.py``):

* Words: ``tf.contrib.learn.preprocessing`` tokenizer regex (TF 1.8)::

      [A-Z]{2,}(?![a-z])|[A-Z][a-z]+(?=[A-Z])|['\\w\\-]+

  With ``delimit_mode=1`` every character between two words (special characters such as
  ``. / ? = &``) becomes a word of its own, in order.
* Rare words (frequency <= ``min_word_freq`` in the *training* set, length > 1) and words whose
  ``<word>`` form exceeds ``max_len_subwords`` characters map to ``<UNKNOWN>``.
* Character-level word representation: characters of ``"<" + word + ">"`` truncated to
  ``max_len_subwords`` (=20), kept even for ``<UNKNOWN>`` words.
* URL character sequence: raw URL characters truncated to ``max_len_chars`` (=200).

Differences from the original (documented in docs/METHODOLOGY.md):
* id 0 = padding and id 1 = explicit unknown (the original reused id 0 for unknown characters).
* Vocabulary ids are assigned in sorted order (original: Python set order, non-deterministic).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

TOKENIZER_RE = re.compile(r"[A-Z]{2,}(?![a-z])|[A-Z][a-z]+(?=[A-Z])|[\'\w\-]+", re.UNICODE)
PAD, UNK = "<PAD>", "<UNKNOWN>"


def regex_words(url: str) -> list[str]:
    return TOKENIZER_RE.findall(url)


def tokenize_words(url: str, delimit_mode: int = 1) -> list[str]:
    """URLNet word tokenisation. delimit_mode 0: words only; 1: words + each special char as a word."""
    words = regex_words(url)
    if delimit_mode == 0:
        return words
    out: list[str] = []
    rest = url
    for w in words:
        idx = rest.find(w)
        if idx < 0:  # cannot happen for findall results, kept for safety
            continue
        out.extend(rest[:idx])
        out.append(w)
        rest = rest[idx + len(w):]
    out.extend(rest)
    return out


def word_chars(word: str, max_len_subwords: int) -> list[str]:
    return list("<" + word + ">")[:max_len_subwords]


@dataclass
class URLNetVocab:
    max_len_chars: int = 200
    max_len_words: int = 200
    max_len_subwords: int = 20
    min_word_freq: int = 1
    delimit_mode: int = 1
    char2id: dict[str, int] = field(default_factory=dict)
    word2id: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ fitting
    def fit(self, urls: Iterable[str]) -> "URLNetVocab":
        urls = list(urls)
        char_counts: Counter = Counter()
        regex_counts: Counter = Counter()
        token_set: set[str] = set()
        for u in urls:
            char_counts.update(u)
            regex_counts.update(regex_words(u))
            token_set.update(tokenize_words(u, self.delimit_mode)[: self.max_len_words])
        char_counts.update("<>")  # boundary symbols of the character-level word representation
        self.char2id = {PAD: 0, UNK: 1}
        for c in sorted(char_counts):
            self.char2id[c] = len(self.char2id)
        self.word2id = {PAD: 0, UNK: 1}
        for w in sorted(token_set):
            if self._is_known_word(w, regex_counts):
                self.word2id[w] = len(self.word2id)
        return self

    def _is_known_word(self, w: str, regex_counts: Counter) -> bool:
        if len(w) + 2 > self.max_len_subwords:  # too long -> <UNKNOWN> (as in the original)
            return False
        if len(w) <= 1:  # single characters (incl. special chars) are always kept
            return True
        return regex_counts.get(w, 0) > self.min_word_freq

    # ------------------------------------------------------------------ encoding
    def encode_chars(self, url: str) -> list[int]:
        c2i = self.char2id
        return [c2i.get(c, 1) for c in url[: self.max_len_chars]] or [0]

    def encode(self, url: str) -> tuple[list[int], list[int], list[list[int]]]:
        """Return (char_ids, word_ids, subword_ids) for one URL (ragged, unpadded)."""
        words = tokenize_words(url, self.delimit_mode)[: self.max_len_words] or [""]
        w2i, c2i = self.word2id, self.char2id
        word_ids = [w2i.get(w, 1) if len(w) + 2 <= self.max_len_subwords else 1 for w in words]
        sub_ids = [[c2i.get(c, 1) for c in word_chars(w, self.max_len_subwords)] for w in words]
        return self.encode_chars(url), word_ids, sub_ids

    def encode_many(self, urls: Iterable[str]) -> list[tuple[list[int], list[int], list[list[int]]]]:
        return [self.encode(u) for u in urls]

    # ------------------------------------------------------------------ io
    @property
    def n_chars(self) -> int:
        return len(self.char2id)

    @property
    def n_words(self) -> int:
        return len(self.word2id)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("max_len_chars", "max_len_words", "max_len_subwords", "min_word_freq",
                                               "delimit_mode", "char2id", "word2id")}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "URLNetVocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls(**json.load(f))
