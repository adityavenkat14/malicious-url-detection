"""PhishTank "online-valid" dump: download (when accessible) or manual import.

Every row in this dump is a URL that PhishTank's community *verified* as phishing and
that was *online* when the dump was produced. Rows receive label 1 (malicious) with
``label_source = "phishtank_verified_online"``. Limitations are documented in
docs/DATASETS.md (community verification, phishing only, shared-hosting domains,
snapshot of currently-online phish only).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.utils.common import get_logger, project_path, save_json, sha256_file, utc_now_iso

log = get_logger(__name__)

DEFAULT_URL = "http://data.phishtank.com/data/online-valid.csv.gz"
KEYED_URL = "http://data.phishtank.com/data/{app_key}/online-valid.csv.gz"
USER_AGENT = "url-research-client/0.1 (academic research)"


def download(raw_dir: str | Path = "data/raw/phishtank", url: str = DEFAULT_URL, app_key: str | None = None,
             timeout: int = 120) -> Path:
    """Download the dump. Uses ``PHISHTANK_APP_KEY`` env var if set (PhishTank may require it)."""
    raw_dir = project_path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    app_key = app_key or os.environ.get("PHISHTANK_APP_KEY")
    src_url = KEYED_URL.format(app_key=app_key) if app_key else url
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    out = raw_dir / f"phishtank_online-valid_{stamp}.csv.gz"
    log.info("Downloading PhishTank dump -> %s", out)
    with requests.get(src_url, headers={"User-Agent": USER_AGENT}, timeout=timeout, stream=True) as r:
        if r.status_code != 200:
            raise RuntimeError(
                f"PhishTank download failed with HTTP {r.status_code}. Register at phishtank.org for an app key "
                f"(set PHISHTANK_APP_KEY) or place a manually downloaded online-valid.csv(.gz) in {raw_dir}.")
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
    meta = {
        "source": "phishtank",
        "requested_url": DEFAULT_URL if not app_key else KEYED_URL.replace("{app_key}", "<APP_KEY>"),
        "retrieved_at_utc": utc_now_iso(),
        "file": out.name,
        "bytes": out.stat().st_size,
        "sha256": sha256_file(out),
    }
    save_json(meta, out.with_suffix("").with_suffix(".meta.json"))
    return out


def latest_raw_file(raw_dir: str | Path = "data/raw/phishtank") -> Path | None:
    raw_dir = project_path(raw_dir)
    files = sorted([p for p in raw_dir.glob("*.csv*") if not p.name.endswith(".meta.json")],
                   key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load(path: str | Path) -> pd.DataFrame:
    """Read a PhishTank CSV(.gz) into the project's standard raw schema."""
    path = project_path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False, compression="infer")
    if "url" not in df.columns:
        raise ValueError(f"{path} does not look like a PhishTank dump (no 'url' column): {list(df.columns)}")
    if "verified" in df.columns:
        n_before = len(df)
        df = df[df["verified"].str.lower() == "yes"]
        if len(df) != n_before:
            log.warning("Dropped %d PhishTank rows not marked verified=yes", n_before - len(df))
    ts = pd.to_datetime(df.get("submission_time"), utc=True, errors="coerce")
    out = pd.DataFrame({
        "url_original": df["url"],
        "label": 1,
        "source": "phishtank",
        "source_id": df.get("phish_id", pd.Series([""] * len(df), index=df.index)),
        "timestamp": ts,
        "label_source": "phishtank_verified_online",
        "source_detail": df.get("target", pd.Series([""] * len(df), index=df.index)),
        "raw_file": path.name,
    })
    return out.reset_index(drop=True)
