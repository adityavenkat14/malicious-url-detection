"""Unified inference for trained checkpoints (URLNet-family .pt or Random Forest .joblib).

A checkpoint directory (``models/checkpoints/<run_id>/``) contains:
  model.pt | model.joblib   - weights + vocabulary / feature list + config
  thresholds.json           - operating points selected on the VALIDATION set by evaluate.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.preprocessing.url_normalize import normalize_url
from src.utils.common import load_json, project_path

DEFAULT_OPERATING_POINT = "val_fpr_0.01"


def prepare_urls(raw_urls) -> tuple[list[str], list[dict]]:
    """Normalise like the training pipeline. Invalid strings are still scored (flagged, never dropped)."""
    urls, flags = [], []
    for r in raw_urls:
        n = normalize_url(r)
        u = n.url if n.url else ("" if r is None else str(r))
        urls.append(u if u else " ")
        flags.append({"url_valid": n.valid, "invalid_reason": "" if n.valid else n.reason, "scheme_added": n.scheme_added})
    return urls, flags


class Predictor:
    def __init__(self, ckpt_dir: str | Path, device: str = "cpu"):
        self.ckpt_dir = project_path(ckpt_dir)
        self.run_id = self.ckpt_dir.name
        thr = self.ckpt_dir / "thresholds.json"
        self.thresholds: dict = load_json(thr) if thr.exists() else {}
        pt, jl = self.ckpt_dir / "model.pt", self.ckpt_dir / "model.joblib"
        if pt.exists():
            import torch

            from src.models.urlnet import build_urlnet
            from src.preprocessing.tokenization import URLNetVocab

            self._torch = torch
            state = torch.load(pt, map_location=device, weights_only=False)
            self.model_type = "urlnet"
            self.vocab = URLNetVocab(**state["vocab"])
            self.model_cfg = state["model_cfg"]
            self.model = build_urlnet(self.model_cfg, self.vocab.n_chars, self.vocab.n_words)
            self.model.load_state_dict(state["state_dict"])
            self.model.eval()
            self.device = torch.device(device)
            self.model.to(self.device)
            self.meta = state.get("meta", {})
            self.checkpoint_file = pt
        elif jl.exists():
            import joblib

            obj = joblib.load(jl)
            self.model_type = "random_forest"
            self.model = obj["model"]
            self.model.set_params(n_jobs=1)  # predictable latency measurements
            self.feature_names = obj["feature_names"]
            self.model_cfg = obj["model_cfg"]
            self.meta = obj.get("meta", {})
            self.checkpoint_file = jl
        else:
            raise FileNotFoundError(f"No model.pt or model.joblib in {self.ckpt_dir}")

    # ------------------------------------------------------------------------------
    def threshold(self, operating_point: str = DEFAULT_OPERATING_POINT) -> float:
        if operating_point in self.thresholds:
            return float(self.thresholds[operating_point]["threshold"])
        if operating_point == "default_0.5":
            return 0.5
        if not self.thresholds:
            raise KeyError(f"{self.run_id} has no thresholds.json (not evaluated yet); only 'default_0.5' is available")
        raise KeyError(f"operating point {operating_point!r} not in {list(self.thresholds)}")

    def predict_proba_normalized(self, urls: list[str], batch_size: int = 512) -> np.ndarray:
        if not urls:
            return np.array([], dtype=np.float64)
        if self.model_type == "random_forest":
            from src.features.lexical import extract_feature_frame

            return self.model.predict_proba(extract_feature_frame(urls).to_numpy())[:, 1]
        from src.training.torch_data import Collate, length_sorted_order, to_device

        torch = self._torch
        tok = self.vocab
        collate = Collate(tok.max_len_chars, tok.max_len_words, tok.max_len_subwords,
                          fixed_length=not self.model_cfg.get("masked_pooling", True))
        if not urls:
            return np.array([])
        enc = self.vocab.encode_many(urls)
        order = length_sorted_order(enc)  # batch similar lengths together, restore order afterwards
        out = []
        with torch.no_grad():
            for i in range(0, len(urls), batch_size):
                items = [(enc[j], -1) for j in order[i:i + batch_size]]
                batch = to_device(collate(items), self.device)
                out.append(torch.softmax(self.model(batch), 1)[:, 1].float().cpu().numpy())
        probs = np.empty(len(urls), dtype=np.float32)
        probs[order] = np.concatenate(out)
        return probs

    def predict(self, raw_urls, operating_point: str = DEFAULT_OPERATING_POINT) -> dict:
        urls, flags = prepare_urls(list(raw_urls))
        probs = self.predict_proba_normalized(urls)
        thr = self.threshold(operating_point)
        return {"normalized_url": urls, "prob_malicious": probs, "pred_label": (probs >= thr).astype(int),
                "threshold": thr, "operating_point": operating_point, "flags": flags}

    def timing(self, raw_urls, repeats: int = 1, single_n: int = 200) -> dict:
        """Wall-clock inference cost incl. normalisation + tokenisation/feature extraction (CPU)."""
        raw_urls = list(raw_urls)
        best = float("inf")
        for _ in range(repeats):
            t = time.perf_counter()
            urls, _ = prepare_urls(raw_urls)
            self.predict_proba_normalized(urls)
            best = min(best, time.perf_counter() - t)
        t = time.perf_counter()
        for u in raw_urls[:single_n]:
            urls, _ = prepare_urls([u])
            self.predict_proba_normalized(urls, batch_size=1)
        single = (time.perf_counter() - t) / max(min(single_n, len(raw_urls)), 1)
        return {"batch_ms_per_url": 1000 * best / max(len(raw_urls), 1), "single_url_ms": 1000 * single,
                "n_urls_batch": len(raw_urls), "n_urls_single": min(single_n, len(raw_urls))}

    def parameter_count(self) -> dict:
        if self.model_type == "urlnet":
            from src.models.urlnet import count_parameters

            return count_parameters(self.model)
        return {"total": int(sum(e.tree_.node_count for e in self.model.estimators_)), "note": "tree nodes"}

    def size_mb(self) -> float:
        return round(self.checkpoint_file.stat().st_size / 2**20, 3)


def is_ready_checkpoint(p: Path) -> bool:
    """A checkpoint is usable once training AND evaluation finished (thresholds.json written)."""
    return p.is_dir() and ((p / "model.pt").exists() or (p / "model.joblib").exists()) and (p / "thresholds.json").exists()


def list_checkpoints(root: str | Path = "models/checkpoints") -> list[Path]:
    root = project_path(root)
    return sorted(p for p in root.iterdir() if is_ready_checkpoint(p)) if root.exists() else []
