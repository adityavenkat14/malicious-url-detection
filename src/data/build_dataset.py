"""Build the processed dataset + manifest from raw sources.

Steps (each one is counted in the manifest so nothing happens silently):
 1. load raw sources (PhishTank, Common Crawl sample, explicitly-mapped custom CSVs)
 2. normalise URLs (``src.preprocessing.url_normalize``) and drop invalid records
 3. remove exact duplicates (normalised URL); drop URLs that carry *both* labels
 4. drop benign candidates whose hostname hosts a verified phish (likely label noise)
 5. cap rows per (registered domain, label) - mirrors URLNet's "<5% per domain" rule
 6. down-sample benign rows if benign/malicious exceeds the configured ratio
 7. save ``dataset.csv.gz`` + ``manifest.json``
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.url_normalize import get_hostname, near_duplicate_key, normalize_url, registered_domain
from src.utils.common import (environment_info, get_logger, load_json, project_path, save_json, sha256_file,
                              utc_now_iso)

log = get_logger(__name__, "reports/logs/prepare_data.log")

SOURCE_DOCS = {
    "phishtank": {
        "description": "PhishTank 'online-valid' dump: community-submitted phishing URLs that were verified by "
                       "PhishTank users and reported online at dump time.",
        "homepage": "https://phishtank.org/developer_info.php",
        "license_note": "PhishTank states its data is available under a Creative Commons Attribution-ShareAlike "
                        "licence (see developer_info page); verify current terms before redistribution.",
        "label_assignment": "label=1 (malicious) because each row is marked verified=yes by PhishTank.",
        "label_limitations": [
            "Phishing only: malware, scam, spam and C2 URLs are not represented.",
            "Community verification can contain errors; compromised legitimate sites appear as phish.",
            "Only URLs online at dump time are included (survivorship bias); old submissions are rare.",
            "Many URLs live on shared/free hosting platforms whose other pages are benign.",
        ],
    },
    "commoncrawl": {
        "description": "Random sample of successfully fetched (HTTP 200, HTML) page URLs from Common Crawl URL "
                       "indexes, obtained via random cluster.idx blocks + HTTP range reads.",
        "homepage": "https://commoncrawl.org/",
        "license_note": "Common Crawl Terms of Use (https://commoncrawl.org/terms-of-use). Index metadata is "
                        "freely accessible; page content belongs to the respective site owners.",
        "label_assignment": "label=0 is an ASSUMPTION ('commoncrawl_assumed_benign_unverified'): appearing in a "
                            "web crawl does not prove a URL is benign. Rows whose hostname also hosts a verified "
                            "phish are removed; residual label noise is expected.",
        "label_limitations": [
            "Not verified against any blocklist; some malicious/compromised pages are expected.",
            "Biased toward crawlable, linked-to pages (deep content pages, popular sites).",
            "Crawler URL canonicalisation/selection differs from how phishing URLs are distributed.",
        ],
    },
}


def _stable_id(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def load_sources(cfg: dict) -> tuple[pd.DataFrame, dict]:
    frames, meta = [], {}
    raw_dir = cfg["paths"]["raw_dir"]
    src = cfg["sources"]
    if src.get("phishtank", {}).get("enabled"):
        from src.data.sources import phishtank

        f = src["phishtank"].get("file") or phishtank.latest_raw_file(f"{raw_dir}/phishtank")
        if f is None:
            raise FileNotFoundError(f"No PhishTank file in {raw_dir}/phishtank - run `python prepare_data.py download` "
                                    "or place online-valid.csv(.gz) there manually.")
        df = phishtank.load(f)
        frames.append(df)
        m = {"file": str(Path(f).name), "rows_loaded": int(len(df)), "sha256": sha256_file(f), **SOURCE_DOCS["phishtank"]}
        mf = Path(project_path(f)).with_suffix("").with_suffix(".meta.json")
        if mf.exists():
            m["download_meta"] = load_json(mf)
        meta["phishtank"] = m
    if src.get("commoncrawl", {}).get("enabled"):
        from src.data.sources import commoncrawl

        f = src["commoncrawl"].get("file") or commoncrawl.latest_raw_file(f"{raw_dir}/commoncrawl")
        if f is None:
            raise FileNotFoundError(f"No Common Crawl sample in {raw_dir}/commoncrawl - run `python prepare_data.py download`.")
        df = commoncrawl.load(f)
        frames.append(df)
        m = {"file": str(Path(f).name), "rows_loaded": int(len(df)), "sha256": sha256_file(f), **SOURCE_DOCS["commoncrawl"]}
        mf = project_path(f).with_name(Path(f).name.replace(".csv.gz", ".meta.json"))
        if mf.exists():
            dm = load_json(mf)
            dm.pop("block_pointers", None)  # kept in the raw meta file; too long for the manifest
            m["download_meta"] = dm
        meta["commoncrawl"] = m
    for spec in src.get("custom_csv") or []:
        from src.data.sources import csv_import

        df, stats = csv_import.load(spec)
        frames.append(df)
        meta[spec["name"]] = {"file": str(spec["path"]), "sha256": sha256_file(spec["path"]), "rows_loaded": int(len(df)),
                              "license_note": spec.get("license", "not stated"), "label_assignment":
                              f"explicit mapping from config: column={spec.get('label_column')}, "
                              f"map={spec.get('label_map')}, fixed_label={spec.get('fixed_label')}", **stats}
    if not frames:
        raise RuntimeError("No data sources enabled.")
    raw = pd.concat(frames, ignore_index=True)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    return raw, meta


def build_dataset(cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.get("seed", 42))
    steps: list[dict] = []

    def record(step: str, df: pd.DataFrame, **extra):
        counts = df["label"].value_counts().to_dict()
        steps.append({"step": step, "rows": int(len(df)), "malicious": int(counts.get(1, 0)),
                      "benign": int(counts.get(0, 0)), **extra})
        log.info("%-40s rows=%d (mal=%d, ben=%d) %s", step, len(df), counts.get(1, 0), counts.get(0, 0), extra or "")

    raw, src_meta = load_sources(cfg)
    record("loaded_raw", raw, by_source=raw["source"].value_counts().to_dict())

    # 2. normalise -------------------------------------------------------------------------
    ncfg = cfg.get("normalization", {})
    norm = [normalize_url(u, ncfg.get("add_missing_scheme", True), ncfg.get("refang", True),
                          ncfg.get("max_url_length", 4096)) for u in raw["url_original"]]
    raw["url"] = [n.url for n in norm]
    raw["valid"] = [n.valid for n in norm]
    raw["invalid_reason"] = [n.reason for n in norm]
    raw["scheme_added"] = [n.scheme_added for n in norm]
    raw["refanged"] = [n.refanged for n in norm]
    invalid = raw[~raw["valid"]]
    inv_counts = invalid.groupby(["source", "invalid_reason"]).size()
    df = raw[raw["valid"]].copy()
    record("after_dropping_invalid", df, invalid_by_source_reason={f"{a}|{b}": int(c) for (a, b), c in inv_counts.items()})

    # 3. exact duplicates + label conflicts ------------------------------------------------------
    df = df.sort_values(["timestamp", "source"], na_position="last", kind="mergesort")
    labels_per_url = df.groupby("url")["label"].nunique()
    conflict_urls = set(labels_per_url[labels_per_url > 1].index)
    if cfg["cleaning"].get("drop_label_conflicts", True) and conflict_urls:
        df = df[~df["url"].isin(conflict_urls)]
    record("after_dropping_label_conflicts", df, conflicting_urls=len(conflict_urls))
    n_before = len(df)
    df = df.drop_duplicates(subset=["url"], keep="first")
    record("after_exact_dedup", df, exact_duplicates_removed=n_before - len(df))

    # derived keys
    df["hostname"] = [get_hostname(u) for u in df["url"]]
    df["registered_domain"] = [registered_domain(h) for h in df["hostname"]]
    df["near_dup_key"] = [near_duplicate_key(u) for u in df["url"]]

    # 4. benign candidates on hosts that served a verified phish -------------------------------
    if cfg["cleaning"].get("drop_benign_if_host_in_malicious", True):
        mal_hosts = set(df.loc[df["label"] == 1, "hostname"])
        ben_host_counts = df.loc[df["label"] == 0, "hostname"].value_counts()
        exempt = set(ben_host_counts[ben_host_counts >= cfg["cleaning"].get("shared_host_min_benign_count", 10**9)].index)
        mask = (df["label"] == 0) & df["hostname"].isin(mal_hosts) & ~df["hostname"].isin(exempt)
        dropped_hosts = df.loc[mask, "hostname"].value_counts().head(25).to_dict()
        df = df[~mask]
        record("after_dropping_benign_on_phish_hosts", df, removed=int(mask.sum()), top_removed_hosts=dropped_hosts)

    # 5. per-domain cap -------------------------------------------------------------------
    cap = cfg["cleaning"].get("max_urls_per_domain_per_label")
    if cap:
        df = df.assign(_r=rng.random(len(df)))
        df["_rank"] = df.groupby(["registered_domain", "label"])["_r"].rank(method="first")
        over = df[df["_rank"] > cap]
        top = over.groupby(["registered_domain", "label"]).size().sort_values(ascending=False).head(25)
        df = df[df["_rank"] <= cap].drop(columns=["_r", "_rank"])
        record("after_domain_cap", df, cap=cap, removed=int(len(over)),
               most_capped={f"{d}|{l}": int(c) for (d, l), c in top.items()})

    # 6. class balance ----------------------------------------------------------------------
    ratio = cfg["cleaning"].get("max_benign_to_malicious_ratio")
    n_mal, n_ben = int((df["label"] == 1).sum()), int((df["label"] == 0).sum())
    if ratio and n_mal and n_ben > ratio * n_mal:
        keep_n = int(ratio * n_mal)
        ben_idx = df.index[df["label"] == 0]
        keep = rng.choice(ben_idx, size=keep_n, replace=False)
        df = df[(df["label"] == 1) | df.index.isin(keep)]
        record("after_benign_downsampling", df, ratio=ratio)
    else:
        record("class_balance_unchanged", df, ratio_limit=ratio, observed_ratio=round(n_ben / max(n_mal, 1), 3))

    # 7. save -------------------------------------------------------------------------------
    df = df.copy()
    df["id"] = [_stable_id(u) for u in df["url"]]
    df["label_name"] = df["label"].map({1: "malicious", 0: "benign"})
    cols = ["id", "url", "url_original", "label", "label_name", "source", "source_id", "label_source", "timestamp",
            "hostname", "registered_domain", "near_dup_key", "scheme_added", "refanged", "source_detail", "raw_file"]
    df = df[cols].sort_values("id").reset_index(drop=True)
    assert df["id"].is_unique, "hash collision in stable ids"
    out = project_path(cfg["paths"]["dataset_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, compression="gzip")

    ts_summary = {}
    for lab, g in df.groupby("label"):
        t = g["timestamp"].dropna()
        ts_summary["malicious" if lab == 1 else "benign"] = {
            "coverage": round(float(g["timestamp"].notna().mean()), 4),
            "min": str(t.min()) if len(t) else None, "max": str(t.max()) if len(t) else None,
            "by_year": {int(k): int(v) for k, v in t.dt.year.value_counts().sort_index().items()},
        }
    manifest = {
        "created_at_utc": utc_now_iso(),
        "dataset_file": str(cfg["paths"]["dataset_file"]),
        "dataset_sha256": sha256_file(out),
        "label_convention": {"1": "malicious", "0": "benign"},
        "rows": int(len(df)),
        "class_counts": {"malicious": int((df["label"] == 1).sum()), "benign": int((df["label"] == 0).sum())},
        "by_source_and_label": {f"{s}|{l}": int(c) for (s, l), c in df.groupby(["source", "label"]).size().items()},
        "unique_hostnames": int(df["hostname"].nunique()),
        "unique_registered_domains": int(df["registered_domain"].nunique()),
        "timestamps": ts_summary,
        "sources": src_meta,
        "processing_steps": steps,
        "config": cfg,
        "environment": environment_info(),
        "notes": [
            "url_original is the untouched source string; url is the conservative normalisation used by models.",
            "Normalisation lower-cases only scheme and host; path/query case, percent-encoding, www., ports, "
            "fragments and trailing slashes are preserved.",
            "No label was inferred from URL content. Labels come only from the source definitions above.",
        ],
    }
    save_json(manifest, cfg["paths"]["manifest_file"])
    log.info("Saved %d rows -> %s and manifest -> %s", len(df), out, cfg["paths"]["manifest_file"])
    return df


def load_processed(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(project_path(cfg["paths"]["dataset_file"]), dtype={"id": str, "url": str}, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["timestamp"] = pd.to_datetime(df["timestamp"].replace("", None), utc=True, errors="coerce")
    return df
