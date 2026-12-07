"""Matplotlib figures (saved as PNG, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(counts: dict, title: str, path: Path) -> None:
    m = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center",
                    color="white" if m[i, j] > m.max() * 0.6 else "black", fontsize=12)
    ax.set_xticks([0, 1], ["benign", "malicious"])
    ax.set_yticks([0, 1], ["benign", "malicious"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_roc(curves: dict[str, tuple], path: Path, title: str = "ROC", log_x: bool = True,
             markers: dict | None = None) -> None:
    """curves: name -> (y_true, scores)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for i, (name, (y, s)) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(np.maximum(fpr, 1e-5) if log_x else fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=1.6, label=name)
    for i, (name, pts) in enumerate((markers or {}).items()):
        for (fx, ty, lab) in pts:
            ax.scatter([max(fx, 1e-5)], [ty], color=PALETTE[i % len(PALETTE)], s=22, zorder=5)
    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(1e-4, 1)
    ax.set_xlabel("False positive rate" + (" (log)" if log_x else ""))
    ax.set_ylabel("True positive rate")
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title(title, fontsize=10)
    _save(fig, path)


def plot_pr(curves: dict[str, tuple], path: Path, title: str = "Precision-Recall") -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for i, (name, (y, s)) in enumerate(curves.items()):
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=PALETTE[i % len(PALETTE)], lw=1.6, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(title, fontsize=10)
    _save(fig, path)


def plot_threshold_curves(sweeps: dict[str, pd.DataFrame], ops: dict, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.2))
    styles = {"validation": "-", "test": "--"}
    for name, df in sweeps.items():
        df = df.sort_values("threshold")
        ax.plot(df["threshold"], df["tpr"], styles.get(name, "-"), color=PALETTE[0], label=f"TPR ({name})")
        ax.plot(df["threshold"], df["fpr"], styles.get(name, "-"), color=PALETTE[1], label=f"FPR ({name})")
    for i, (name, op) in enumerate(ops.items()):
        ax.axvline(op["threshold"], color=PALETTE[2 + i % 5], lw=0.9, alpha=0.8, label=f"{name} = {op['threshold']:.4f}")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("threshold on P(malicious)")
    ax.set_ylabel("rate (symlog)")
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.5, loc="center left")
    ax.set_title(title, fontsize=10)
    _save(fig, path)


def plot_loss_curves(history_csv: Path, path: Path, title: str) -> None:
    h = pd.read_csv(history_csv)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(h["epoch"], h["train_loss"], "o-", color=PALETTE[0], label="train loss (weighted)")
    ax.plot(h["epoch"], h["val_loss"], "s-", color=PALETTE[1], label="validation loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_bar_comparison(df: pd.DataFrame, metric: str, path: Path, title: str) -> None:
    """df: columns model, split_type, <metric>_mean, <metric>_std."""
    split_types = list(dict.fromkeys(df["split_type"]))
    models = list(dict.fromkeys(df["model"]))
    x = np.arange(len(split_types))
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, m in enumerate(models):
        sub = df[df["model"] == m].set_index("split_type").reindex(split_types)
        ax.bar(x + i * w, sub[f"{metric}_mean"], w, yerr=sub[f"{metric}_std"].fillna(0), capsize=3,
               color=PALETTE[i % len(PALETTE)], label=m)
    ax.set_xticks(x + w * (len(models) - 1) / 2, split_types)
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_title(title, fontsize=10)
    _save(fig, path)
