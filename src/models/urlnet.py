"""URLNet (Le et al., 2018) in PyTorch + the proposed per-word character-CNN variant.

Model A - ``URLNet`` with ``aggregator="sum"`` and ``word_combine="add"`` is the original
architecture (embedding mode 5, "char + char-level word CNN"), ported from the official
TensorFlow code (https://github.com/Antimalweb/URLNet, ``TextCNN.py``, Apache-2.0):

    char branch : Emb(32) -> Conv{3,4,5,6}x256 -> ReLU -> max-pool -> dropout -> FC 1024->512
    word branch : Emb_w(word) + SUM_c Emb_c(char in word) -> Conv{3,4,5,6}x256 -> ReLU -> max-pool
                  -> dropout -> FC 1024->512
    head        : concat(1024) -> FC512-ReLU -> FC256-ReLU -> FC128-ReLU -> FC2 (softmax)

Model B (proposed, *to be validated*) - identical except that the character-level word
embedding is produced by a small CNN over the characters of each word
(``aggregator="cnn"``), which keeps local character order inside each word instead of the
order-free sum. Other aggregators (mean, max, sum_cnn, bigru) are available for ablations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_linear(m: nn.Linear) -> None:
    nn.init.xavier_uniform_(m.weight)  # tf.contrib.layers.xavier_initializer
    nn.init.constant_(m.bias, 0.1)  # tf.constant(0.1)


def _init_embedding(e: nn.Embedding) -> None:
    nn.init.uniform_(e.weight, -1.0, 1.0)  # tf.random_uniform(-1, 1)
    if e.padding_idx is not None:
        with torch.no_grad():
            e.weight[e.padding_idx].zero_()


class MultiConvMaxPool(nn.Module):
    """Parallel 1-D convolutions of several widths, ReLU, global max-pool over time.

    If ``lengths`` is given, windows that start beyond the valid part of the sequence are
    ignored, which makes the output independent of how much padding the batch has.
    """

    def __init__(self, in_dim: int, num_filters: int, filter_sizes: list[int], tf_init: bool = True):
        super().__init__()
        self.filter_sizes = list(filter_sizes)
        self.convs = nn.ModuleList(nn.Conv1d(in_dim, num_filters, h) for h in self.filter_sizes)
        if tf_init:
            for c in self.convs:  # tf.truncated_normal(stddev=0.1), bias 0.1
                nn.init.trunc_normal_(c.weight, std=0.1, a=-0.2, b=0.2)
                nn.init.constant_(c.bias, 0.1)
        self.out_dim = num_filters * len(self.filter_sizes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = x.transpose(1, 2)  # (B, D, L)
        max_h = max(self.filter_sizes)
        if x.size(2) < max_h:
            x = F.pad(x, (0, max_h - x.size(2)))
        outs = []
        for conv, h in zip(self.convs, self.filter_sizes):
            y = F.relu(conv(x))  # (B, F, L-h+1) ; ReLU => values >= 0 so masking with 0 is exact
            if lengths is not None:
                n_win = (lengths - h + 1).clamp(min=1)
                valid = torch.arange(y.size(2), device=y.device)[None, :] < n_win[:, None]
                y = y.masked_fill(~valid[:, None, :], 0.0)
            outs.append(y.max(dim=2).values)
        return torch.cat(outs, dim=1)


class CharWordAggregator(nn.Module):
    """Turns the characters of each word (N, C, D) into one vector per word (N, D_out)."""

    MODES = ("sum", "mean", "max", "cnn", "sum_cnn", "bigru")

    def __init__(self, mode: str, emb_dim: int, cnn_filters: int = 64, cnn_kernel_sizes=(2, 3, 4),
                 gru_hidden: int = 32):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"aggregator must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        if mode in ("cnn", "sum_cnn"):
            self.kernel_sizes = list(cnn_kernel_sizes)
            self.convs = nn.ModuleList(nn.Conv1d(emb_dim, cnn_filters, k) for k in self.kernel_sizes)
            self.proj = nn.Linear(cnn_filters * len(self.kernel_sizes), emb_dim)
            for c in self.convs:
                nn.init.kaiming_uniform_(c.weight, nonlinearity="relu")
                nn.init.zeros_(c.bias)
            nn.init.xavier_uniform_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        if mode == "bigru":
            self.gru = nn.GRU(emb_dim, gru_hidden, batch_first=True, bidirectional=True)
            self.proj = nn.Linear(2 * gru_hidden, emb_dim)

    def _cnn(self, e: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = e.transpose(1, 2)
        max_k = max(self.kernel_sizes)
        if x.size(2) < max_k:
            x = F.pad(x, (0, max_k - x.size(2)))
        outs = []
        for conv, k in zip(self.convs, self.kernel_sizes):
            y = F.relu(conv(x))
            n_win = (lengths - k + 1).clamp(min=1)
            valid = torch.arange(y.size(2), device=y.device)[None, :] < n_win[:, None]
            outs.append(y.masked_fill(~valid[:, None, :], 0.0).max(dim=2).values)
        return self.proj(torch.cat(outs, dim=1))

    def forward(self, e: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # e: (N, C, D) character embeddings, mask: (N, C) bool, N = number of (non-padding) words
        m = mask.unsqueeze(-1).to(e.dtype)
        lengths = mask.sum(1)
        if self.mode == "sum":  # original URLNet: order-free sum of character embeddings
            return (e * m).sum(1)
        if self.mode == "mean":
            return (e * m).sum(1) / lengths.clamp(min=1).unsqueeze(-1).to(e.dtype)
        if self.mode == "max":
            out = e.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
            return torch.where(torch.isinf(out), torch.zeros_like(out), out)
        if self.mode == "cnn":
            return self._cnn(e, lengths)
        if self.mode == "sum_cnn":
            return (e * m).sum(1) + self._cnn(e, lengths)
        # bigru
        packed = nn.utils.rnn.pack_padded_sequence(e, lengths.clamp(min=1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=e.size(1))
        out = out.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        return self.proj(out)


class URLNet(nn.Module):
    def __init__(self, n_chars: int, n_words: int, emb_dim: int = 32, num_filters: int = 256,
                 filter_sizes=(3, 4, 5, 6), dropout: float = 0.5, hidden_sizes=(512, 256, 128),
                 branch_dim: int = 512, emb_mode: int = 5, aggregator: str = "sum", word_combine: str = "add",
                 branch_activation: str = "none", masked_pooling: bool = True, agg_cnn_filters: int = 64,
                 agg_cnn_kernel_sizes=(2, 3, 4), agg_gru_hidden: int = 32, **_ignored):
        super().__init__()
        if emb_mode not in (1, 2, 3, 4, 5):
            raise ValueError("emb_mode must be 1..5 (see URLNet paper/README)")
        self.emb_mode = emb_mode
        self.use_char = emb_mode in (1, 3, 5)
        self.use_word = emb_mode in (2, 3, 4, 5)
        self.use_subword = emb_mode in (4, 5)
        self.masked_pooling = masked_pooling
        self.word_combine = word_combine
        self.aggregator_name = aggregator
        k = emb_dim
        if self.use_char:
            self.char_seq_emb = nn.Embedding(n_chars, k, padding_idx=0)
            _init_embedding(self.char_seq_emb)
            self.char_conv = MultiConvMaxPool(k, num_filters, filter_sizes)
        if self.use_word:
            self.word_emb = nn.Embedding(n_words, k, padding_idx=0)
            _init_embedding(self.word_emb)
            self.word_conv = MultiConvMaxPool(k, num_filters, filter_sizes)
        if self.use_subword:
            self.subword_emb = nn.Embedding(n_chars, k, padding_idx=0)
            _init_embedding(self.subword_emb)
            self.aggregator = CharWordAggregator(aggregator, k, agg_cnn_filters, agg_cnn_kernel_sizes, agg_gru_hidden)
            if word_combine in ("concat", "gate"):
                self.combine = nn.Linear(2 * k, k)
                _init_linear(self.combine)
            elif word_combine != "add":
                raise ValueError("word_combine must be add | concat | gate")
        self.dropout = nn.Dropout(dropout)
        pooled = num_filters * len(filter_sizes)
        if self.use_char and self.use_word:
            self.char_fc = nn.Linear(pooled, branch_dim)
            self.word_fc = nn.Linear(pooled, branch_dim)
            _init_linear(self.char_fc)
            _init_linear(self.word_fc)
            head_in = 2 * branch_dim
        else:
            head_in = pooled
        self.branch_act = nn.ReLU() if branch_activation == "relu" else nn.Identity()
        layers, d = [], head_in
        for h in hidden_sizes:
            lin = nn.Linear(d, h)
            _init_linear(lin)
            layers += [lin, nn.ReLU()]
            d = h
        out = nn.Linear(d, 2)
        _init_linear(out)
        layers.append(out)
        self.head = nn.Sequential(*layers)

    # ---------------------------------------------------------------------------------
    def word_representation(self, word_ids, sub_ids) -> torch.Tensor:
        w = self.word_emb(word_ids)  # (B, W, k)
        if not self.use_subword:
            return w
        B, W, C = sub_ids.shape
        sub_mask = sub_ids != 0
        word_has_chars = sub_mask.any(-1)  # (B, W) padding words have no characters
        cw = torch.zeros_like(w)
        if word_has_chars.any():
            idx = word_has_chars.nonzero(as_tuple=True)
            sub, msk = sub_ids[idx], sub_mask[idx]  # (N, C) non-padding words only
            lens = msk.sum(1)
            out = torch.zeros(sub.size(0), w.size(-1), dtype=w.dtype, device=w.device)
            # length buckets: trailing padding is trimmed per bucket; aggregators are padding-invariant
            lo = 0
            for hi in (5, 10, C):
                sel = (lens > lo) & (lens <= hi)
                lo = hi
                if sel.any():
                    L = int(lens[sel].max())
                    out[sel] = self.aggregator(self.subword_emb(sub[sel, :L]), msk[sel, :L]).to(out.dtype)
            cw[idx] = out
        if self.word_combine == "add":  # original URLNet: URL_w + URL_cw
            return w + cw
        z = torch.cat([w, cw], dim=-1)
        if self.word_combine == "concat":
            return self.combine(z)
        g = torch.sigmoid(self.combine(z))
        return g * w + (1 - g) * cw

    def forward(self, batch: dict) -> torch.Tensor:
        feats = []
        if self.use_word:
            wr = self.word_representation(batch["word_ids"], batch.get("sub_ids"))
            pooled = self.word_conv(wr, batch["word_len"] if self.masked_pooling else None)
            pooled = self.dropout(pooled)
            feats.append(self.branch_act(self.word_fc(pooled)) if self.use_char else pooled)
        if self.use_char:
            ce = self.char_seq_emb(batch["char_ids"])
            pooled = self.dropout(self.char_conv(ce, batch["char_len"] if self.masked_pooling else None))
            feats.append(self.branch_act(self.char_fc(pooled)) if self.use_word else pooled)
        return self.head(torch.cat(feats, dim=1))  # logits (B, 2)

    @torch.no_grad()
    def predict_proba(self, batch: dict) -> torch.Tensor:
        return torch.softmax(self.forward(batch), dim=1)[:, 1]


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = sum(p.numel() for n, p in model.named_parameters() if "emb" in n)
    return {"total": int(total), "trainable": int(trainable), "embedding": int(emb), "non_embedding": int(total - emb)}


def build_urlnet(model_cfg: dict, n_chars: int, n_words: int) -> URLNet:
    kw = {k: v for k, v in model_cfg.items() if k not in ("type", "name", "description")}
    for key in ("filter_sizes", "hidden_sizes", "agg_cnn_kernel_sizes"):
        if key in kw and kw[key] is not None:
            kw[key] = tuple(kw[key])
    return URLNet(n_chars=n_chars, n_words=n_words, **kw)
