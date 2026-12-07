"""Torch dataset + padding collate for URLNet-style inputs."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

Encoding = tuple[list[int], list[int], list[list[int]]]


class EncodedURLDataset(Dataset):
    def __init__(self, encodings: list[Encoding], labels=None):
        self.enc = encodings
        self.labels = None if labels is None else np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.enc)

    def __getitem__(self, i):
        return self.enc[i], (-1 if self.labels is None else int(self.labels[i]))


class Collate:
    """Pads a batch. ``fixed_length=True`` reproduces the original fixed 200/200/20 padding."""

    def __init__(self, max_len_chars: int = 200, max_len_words: int = 200, max_len_subwords: int = 20,
                 fixed_length: bool = False):
        self.mc, self.mw, self.ms = max_len_chars, max_len_words, max_len_subwords
        self.fixed = fixed_length

    def __call__(self, items):
        encs = [it[0] for it in items]
        labels = torch.tensor([it[1] for it in items], dtype=torch.long)
        B = len(encs)
        char_len = np.array([len(e[0]) for e in encs])
        word_len = np.array([len(e[1]) for e in encs])
        Lc = self.mc if self.fixed else int(char_len.max())
        W = self.mw if self.fixed else int(word_len.max())
        C = self.ms if self.fixed else max(len(s) for e in encs for s in e[2])
        char_ids = np.zeros((B, Lc), dtype=np.int64)
        word_ids = np.zeros((B, W), dtype=np.int64)
        sub_ids = np.zeros((B, W, C), dtype=np.int64)
        for b, (c, w, s) in enumerate(encs):
            char_ids[b, : len(c)] = c
            word_ids[b, : len(w)] = w
            for j, chars in enumerate(s):
                sub_ids[b, j, : len(chars)] = chars
        return {
            "char_ids": torch.from_numpy(char_ids), "char_len": torch.from_numpy(char_len),
            "word_ids": torch.from_numpy(word_ids), "word_len": torch.from_numpy(word_len),
            "sub_ids": torch.from_numpy(sub_ids), "labels": labels,
        }


class SortishBatchSampler(torch.utils.data.Sampler):
    """Seeded length-bucketed batching (training efficiency on CPU).

    Indices are shuffled, cut into chunks of ``batch_size * chunk_batches``, each chunk is sorted by
    URL length and split into batches, and the batch order is shuffled. With masked pooling the model
    output does not depend on padding, so this only changes which URLs share a batch.
    """

    def __init__(self, lengths, batch_size: int, seed: int = 0, chunk_batches: int = 50):
        self.lengths = np.asarray(lengths)
        self.bs = batch_size
        self.chunk = batch_size * chunk_batches
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000003 * self.epoch)
        self.epoch += 1
        idx = rng.permutation(len(self.lengths))
        batches = []
        for s in range(0, len(idx), self.chunk):
            c = idx[s:s + self.chunk]
            c = c[np.argsort(self.lengths[c], kind="stable")]
            batches.extend(c[i:i + self.bs].tolist() for i in range(0, len(c), self.bs))
        for j in rng.permutation(len(batches)):
            yield batches[j]

    def __len__(self) -> int:
        return (len(self.lengths) + self.bs - 1) // self.bs


def length_sorted_order(encodings) -> np.ndarray:
    """Order that sorts URLs by character length (for fast inference); invert with np.argsort."""
    return np.argsort([len(e[0]) for e in encodings], kind="stable")


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
