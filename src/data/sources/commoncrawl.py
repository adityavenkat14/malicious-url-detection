"""Common Crawl URL sampler (candidate *benign* URLs).

How it works (no API key needed):
1. For each crawl (e.g. ``CC-MAIN-2026-47``) read random byte ranges of the crawl's
   ``cluster.idx`` (~100 MB, never downloaded in full). Each line of that file points
   to one gzip block of ~3,000 CDX records inside a ``cdx-000NN.gz`` shard.
2. Fetch each selected block with an HTTP Range request and decompress it.
3. Keep successfully fetched HTML pages (status 200, text/html) and sample a few URLs
   per block, with a per-hostname cap, so that one site cannot dominate.

The sampled block pointers and parameters are written next to the output so that the
sample can be reproduced exactly.

IMPORTANT: Common Crawl is a crawl of the public web, not a whitelist. A URL being in
Common Crawl does NOT prove it is benign. These rows are labelled 0 with
``label_source = "commoncrawl_assumed_benign_unverified"`` and the limitation is
documented in docs/DATASETS.md.
"""
from __future__ import annotations

import gzip
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from src.utils.common import get_logger, project_path, save_json, sha256_file, utc_now_iso
from src.utils.progress import progress

log = get_logger(__name__)
BASE = "https://data.commoncrawl.org/cc-index/collections/{crawl}/indexes/"
USER_AGENT = "url-research-client/0.1 (academic research; small sampled index reads)"


def _get(session: requests.Session, url: str, byte_range: tuple[int, int] | None = None, retries: int = 5,
         timeout: int = 60) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    delay = 2.0
    for attempt in range(retries):
        try:
            r = session.get(url, headers=headers, timeout=timeout)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
        except Exception as e:  # network hiccup / throttling -> exponential back-off
            if attempt == retries - 1:
                raise
            log.debug("retry %s (%s)", url, e)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError("unreachable")


def _content_length(session: requests.Session, url: str) -> int:
    r = session.head(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    return int(r.headers["Content-Length"])


def sample_block_pointers(session, crawl: str, n_blocks: int, rng: random.Random) -> list[dict]:
    idx_url = BASE.format(crawl=crawl) + "cluster.idx"
    size = _content_length(session, idx_url)
    pointers, seen = [], set()
    attempts = 0
    while len(pointers) < n_blocks and attempts < n_blocks * 3:
        attempts += 1
        off = rng.randrange(0, max(1, size - 4096))
        chunk = _get(session, idx_url, (off, off + 4095)).decode("utf-8", "replace")
        lines = chunk.split("\n")
        if len(lines) < 3:
            continue
        line = lines[1]  # first complete line after the random offset
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        key = parts[0]
        if key in seen:
            continue
        seen.add(key)
        pointers.append({"crawl": crawl, "first_key": key, "cdx_file": parts[1], "offset": int(parts[2]),
                         "length": int(parts[3])})
    return pointers


def fetch_block(session, ptr: dict) -> list[dict]:
    url = BASE.format(crawl=ptr["crawl"]) + ptr["cdx_file"]
    raw = _get(session, url, (ptr["offset"], ptr["offset"] + ptr["length"] - 1))
    text = gzip.decompress(raw).decode("utf-8", "replace")
    recs = []
    for line in text.splitlines():
        try:
            _surt, ts, js = line.split(" ", 2)
            d = json.loads(js)
        except ValueError:
            continue
        d["timestamp"] = ts
        recs.append(d)
    return recs


def _select_from_block(recs: list[dict], ptr: dict, max_per_block: int, max_per_host: int,
                       rng: random.Random) -> list[dict]:
    good = []
    for d in recs:
        mime = (d.get("mime-detected") or d.get("mime") or "").lower()
        u = d.get("url", "")
        if d.get("status") != "200" or "html" not in mime or not u.lower().startswith(("http://", "https://")):
            continue
        good.append(d)
    rng.shuffle(good)
    per_host: dict[str, int] = {}
    out = []
    for d in good:
        host = d["url"].split("://", 1)[1].split("/", 1)[0].split("?", 1)[0].lower()
        if per_host.get(host, 0) >= max_per_host:
            continue
        per_host[host] = per_host.get(host, 0) + 1
        out.append({"url": d["url"], "timestamp": d["timestamp"], "status": d.get("status"),
                    "mime": d.get("mime-detected") or d.get("mime"), "crawl": ptr["crawl"],
                    "cdx_file": ptr["cdx_file"], "block_offset": ptr["offset"]})
        if len(out) >= max_per_block:
            break
    return out


def download(raw_dir: str | Path = "data/raw/commoncrawl", crawls: list[str] | None = None,
             blocks_per_crawl: int = 200, max_urls_per_block: int = 60, max_urls_per_host_per_block: int = 10,
             seed: int = 20240601, workers: int = 4) -> Path:
    raw_dir = project_path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    crawls = crawls or ["CC-MAIN-2026-47"]
    session = requests.Session()
    rows, all_ptrs = [], []
    for crawl in crawls:
        rng = random.Random(f"{seed}-{crawl}")
        log.info("[%s] sampling %d block pointers from cluster.idx", crawl, blocks_per_crawl)
        ptrs = sample_block_pointers(session, crawl, blocks_per_crawl, rng)
        all_ptrs.extend(ptrs)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as ex, \
                progress(total=len(ptrs), desc=f"{crawl} blocks", unit="block") as bar:
            futs = {ex.submit(fetch_block, session, p): p for p in ptrs}
            for fut in as_completed(futs):
                bar.update(1)
                p = futs[fut]
                try:
                    recs = fut.result()
                except Exception as e:
                    log.warning("[%s] block %s@%d failed: %s", crawl, p["cdx_file"], p["offset"], e)
                    continue
                brng = random.Random(f"{seed}-{crawl}-{p['cdx_file']}-{p['offset']}")
                rows.extend(_select_from_block(recs, p, max_urls_per_block, max_urls_per_host_per_block, brng))
                done += 1
                if done % 50 == 0:
                    log.info("[%s] %d/%d blocks fetched, %d URLs so far", crawl, done, len(ptrs), len(rows))
    df = pd.DataFrame(rows)
    tag = "_".join(c.replace("CC-MAIN-", "") for c in crawls)
    out = raw_dir / f"commoncrawl_sample_{tag}_seed{seed}.csv.gz"
    df.to_csv(out, index=False, compression="gzip")
    save_json({
        "source": "commoncrawl",
        "method": "random cluster.idx block sampling + HTTP range reads of cdx shards",
        "crawls": crawls, "blocks_per_crawl": blocks_per_crawl, "max_urls_per_block": max_urls_per_block,
        "max_urls_per_host_per_block": max_urls_per_host_per_block, "seed": seed,
        "retrieved_at_utc": utc_now_iso(), "file": out.name, "rows": int(len(df)), "sha256": sha256_file(out),
        "block_pointers": all_ptrs,
    }, out.with_name(out.name.replace(".csv.gz", ".meta.json")))
    log.info("Saved %d Common Crawl URLs -> %s", len(df), out)
    return out


def latest_raw_file(raw_dir: str | Path = "data/raw/commoncrawl") -> Path | None:
    files = sorted(project_path(raw_dir).glob("commoncrawl_sample_*.csv.gz"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def load(path: str | Path) -> pd.DataFrame:
    path = project_path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    ts = pd.to_datetime(df["timestamp"], format="%Y%m%d%H%M%S", utc=True, errors="coerce")
    return pd.DataFrame({
        "url_original": df["url"],
        "label": 0,
        "source": "commoncrawl",
        "source_id": df["crawl"] + ":" + df["cdx_file"] + ":" + df["block_offset"].astype(str),
        "timestamp": ts,
        "label_source": "commoncrawl_assumed_benign_unverified",
        "source_detail": df["crawl"],
        "raw_file": path.name,
    })
