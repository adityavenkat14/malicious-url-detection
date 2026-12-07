"""Import additional labelled CSV datasets supplied later.

Labels are NEVER guessed. Each custom source must declare, in configs/data.yaml:

    custom_csv:
      - name: my_dataset
        path: data/raw/custom/my_dataset.csv
        url_column: url
        label_column: type              # or null + fixed_label
        label_map: {phishing: 1, malware: 1, benign: 0}   # every value must be mapped
        fixed_label: null               # e.g. 1 if the whole file is malicious (explicit only)
        timestamp_column: null
        license: "..."                  # documented in the manifest

Rows whose label value is not in ``label_map`` are dropped *and counted* in the manifest.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from src.utils.common import get_logger, project_path

log = get_logger(__name__)

# Column names commonly used for URLs / labels (used for *suggestions* only).
URL_COLUMN_CANDIDATES = ["url", "urls", "URL", "Url", "link", "domain", "website", "uri", "address"]
LABEL_COLUMN_CANDIDATES = ["label", "labels", "Label", "class", "Class", "type", "target", "is_malicious",
                           "malicious", "status", "result", "y", "category"]


_ALT_SEPARATORS = (",", "\t", ";", "|")


def _default_separator(name: str) -> str:
    n = name.lower()
    for ext in (".gz", ".zip", ".bz2", ".xz"):
        if n.endswith(ext):
            n = n[: -len(ext)]
    return "\t" if n.endswith((".tsv", ".txt")) else ","


def read_any_csv(src, name: str | None = None) -> pd.DataFrame:
    """Read a delimited text file (path or uploaded file object) as strings, without guessing aggressively.

    * The separator comes from the file extension (``.tsv``/``.txt`` -> tab, otherwise comma).
    * Only if that yields a single column whose *header* contains another common separator
      (``, ; | tab``) is the file re-read with that separator (e.g. Excel "semicolon CSV").
      URLs are never split on letters or URL punctuation.
    * A UTF-8 byte-order mark is stripped from the header; latin-1 is used if UTF-8 fails.
    * An empty file raises ``ValueError``.
    """
    if hasattr(src, "read"):
        raw = src.getvalue() if hasattr(src, "getvalue") else src.read()  # getvalue(): independent of read position
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        name = name or getattr(src, "name", "upload.csv")

        def _read(sep: str, enc: str) -> pd.DataFrame:
            return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, sep=sep, encoding=enc)
    else:
        path = project_path(src)
        name = name or path.name

        def _read(sep: str, enc: str) -> pd.DataFrame:
            return pd.read_csv(path, dtype=str, keep_default_na=False, sep=sep, compression="infer", encoding=enc)

    def _read_any_encoding(sep: str) -> pd.DataFrame:
        try:
            return _read(sep, "utf-8-sig")
        except UnicodeDecodeError:
            return _read(sep, "latin-1")

    sep = _default_separator(name)
    try:
        df = _read_any_encoding(sep)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"{name}: the file is empty (no header row)") from e
    if df.shape[1] == 1:
        header = str(df.columns[0])
        alts = [s for s in _ALT_SEPARATORS if s != sep and s in header]
        if alts:
            alt = max(alts, key=header.count)
            df_alt = _read_any_encoding(alt)
            if df_alt.shape[1] > 1:
                log.info("%s: single column with %r in the header -> re-read with separator %r", name, alt, alt)
                df = df_alt
    return df


def load(spec: dict) -> tuple[pd.DataFrame, dict]:
    """Load one custom source according to its explicit spec. Returns (rows, stats)."""
    name = spec["name"]
    path = project_path(spec["path"])
    df = read_any_csv(path)
    url_col = spec["url_column"]
    if url_col not in df.columns:
        raise ValueError(f"[{name}] url_column {url_col!r} not found. Columns: {list(df.columns)}")
    stats = {"rows_read": int(len(df))}
    if spec.get("label_column"):
        lab_col = spec["label_column"]
        label_map = {str(k).strip().lower(): int(v) for k, v in (spec.get("label_map") or {}).items()}
        if not label_map:
            raise ValueError(f"[{name}] label_map is required when label_column is given (labels are never guessed)")
        raw_vals = df[lab_col].astype(str).str.strip().str.lower()
        mapped = raw_vals.map(label_map)
        unmapped = raw_vals[mapped.isna()].value_counts().to_dict()
        if unmapped:
            log.warning("[%s] dropping %d rows with unmapped label values: %s", name, int(mapped.isna().sum()), unmapped)
        stats["dropped_unmapped_label"] = int(mapped.isna().sum())
        stats["unmapped_label_values"] = {str(k): int(v) for k, v in list(unmapped.items())[:50]}
        df = df[mapped.notna()].copy()
        labels = mapped[mapped.notna()].astype(int)
    elif spec.get("fixed_label") is not None:
        labels = pd.Series(int(spec["fixed_label"]), index=df.index)
    else:
        raise ValueError(f"[{name}] needs label_column+label_map or an explicit fixed_label")
    ts_col = spec.get("timestamp_column")
    ts = pd.to_datetime(df[ts_col], utc=True, errors="coerce") if ts_col else pd.NaT
    out = pd.DataFrame({
        "url_original": df[url_col],
        "label": labels.values,
        "source": name,
        "source_id": df.index.astype(str),
        "timestamp": ts,
        "label_source": f"custom:{name}:{spec.get('label_column') or 'fixed_label'}",
        "source_detail": spec.get("license", ""),
        "raw_file": path.name,
    })
    return out.reset_index(drop=True), stats


def suggest_columns(df: pd.DataFrame) -> dict:
    """Heuristic suggestions for URL/label columns. The caller must confirm ambiguous cases."""
    cols = list(df.columns)
    url_cands = [c for c in cols if c in URL_COLUMN_CANDIDATES or c.strip().lower() in [u.lower() for u in URL_COLUMN_CANDIDATES]]
    if not url_cands:  # fall back: columns whose values look like URLs/hosts
        for c in cols:
            sample = df[c].astype(str).head(200)
            if len(sample) and (sample.str.contains(r"[./]", regex=True).mean() > 0.9) and sample.str.len().mean() > 6:
                url_cands.append(c)
    label_cands = [c for c in cols if c.strip().lower() in [l.lower() for l in LABEL_COLUMN_CANDIDATES]]
    return {"url_candidates": url_cands, "label_candidates": label_cands}
