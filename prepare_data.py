"""Dataset pipeline CLI.

    python prepare_data.py download            # fetch PhishTank + Common Crawl sample
    python prepare_data.py build               # normalise, clean, dedupe, balance -> data/processed
    python prepare_data.py split               # random / domain-disjoint / temporal splits x seeds
    python prepare_data.py all                 # all of the above
    python prepare_data.py smoke               # build + split the tiny synthetic smoke sample ONLY
"""
from __future__ import annotations

import argparse

from src.utils.common import get_logger, load_config, parse_overrides

log = get_logger("prepare_data", "reports/logs/prepare_data.log")


def cmd_download(cfg: dict) -> None:
    src = cfg["sources"]
    if src.get("phishtank", {}).get("enabled"):
        from src.data.sources import phishtank

        try:
            phishtank.download(f"{cfg['paths']['raw_dir']}/phishtank", url=src["phishtank"]["url"])
        except Exception as e:  # keep going: manual import remains possible
            log.error("PhishTank download failed: %s", e)
    if src.get("commoncrawl", {}).get("enabled"):
        from src.data.sources import commoncrawl

        c = src["commoncrawl"]
        commoncrawl.download(f"{cfg['paths']['raw_dir']}/commoncrawl", crawls=c["crawls"],
                             blocks_per_crawl=c["blocks_per_crawl"], max_urls_per_block=c["max_urls_per_block"],
                             max_urls_per_host_per_block=c["max_urls_per_host_per_block"], seed=c["sample_seed"],
                             workers=c.get("workers", 4))


def cmd_build(cfg: dict) -> None:
    from src.data.build_dataset import build_dataset

    build_dataset(cfg)


def cmd_split(cfg: dict) -> None:
    from src.data.splits import make_all_splits

    make_all_splits(cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "build", "split", "all", "smoke"])
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="override config values, e.g. cleaning.max_urls_per_domain_per_label=500")
    args = ap.parse_args()
    if args.command == "smoke":
        cfg = load_config("configs/smoke_data.yaml", parse_overrides(args.set))
        from src.data.smoke_sample import write_smoke_sample

        write_smoke_sample(cfg)
        cmd_build(cfg)
        cmd_split(cfg)
        return
    cfg = load_config(args.config, parse_overrides(args.set))
    if args.command in ("download", "all"):
        cmd_download(cfg)
    if args.command in ("build", "all"):
        cmd_build(cfg)
    if args.command in ("split", "all"):
        cmd_split(cfg)


if __name__ == "__main__":
    main()
