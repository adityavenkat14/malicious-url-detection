"""Train (and evaluate) models over split types and seeds.

Examples
    python train.py                                            # full experiment (configs/experiment.yaml)
    python train.py --models urlnet_baseline --split-types domain --seeds 42
    python train.py --experiment configs/smoke_experiment.yaml # tiny smoke run on synthetic sample data
    python train.py --models urlnet_pwcnn --set model.aggregator=bigru --tag agg_bigru   # ablation

Outputs per run (run_id = <model>[_<tag>]__<split_type>__seed<seed>):
    models/checkpoints/<run_id>/model.pt|model.joblib, thresholds.json
    models/configurations/<run_id>.yaml      (fully resolved config)
    reports/runs/<run_id>/                   (logs, history, predictions, metrics.json, figures/)
"""
from __future__ import annotations

import argparse
import time

import yaml

from src.data.build_dataset import load_processed
from src.evaluation.evaluate_run import evaluate_run, save_predictions
from src.utils.common import get_logger, load_config, parse_overrides, project_path, save_json
from src.utils.progress import fmt_duration

log = get_logger("train", "reports/logs/train.log")


def split_frames(df_all, split_csv):
    import pandas as pd

    sp = pd.read_csv(split_csv, dtype=str)
    d = df_all.merge(sp, on="id", how="inner")
    return {k: d[d["split"] == k].reset_index(drop=True) for k in ("train", "val", "test")}


def run_one(model_name: str, model_cfg: dict, split_type: str, seed: int, data_cfg: dict, df_all, eval_cfg: dict,
            tag: str = "", skip_existing: bool = False, feature_table=None, out_root: str = "") -> dict | None:
    split_name = "temporal" if split_type == "temporal" else f"{split_type}_seed{seed}"
    split_csv = project_path(data_cfg["paths"]["splits_dir"]) / f"{split_name}.csv"
    if not split_csv.exists():
        log.warning("split %s not found (%s) - skipping", split_name, split_csv)
        return None
    mname = model_name + (f"_{tag}" if tag else "")
    run_id = f"{mname}__{split_type}__seed{seed}"
    run_dir = project_path(f"{out_root}reports/runs") / run_id
    ckpt_dir = project_path(f"{out_root}models/checkpoints") / run_id
    if skip_existing and (run_dir / "metrics.json").exists():
        log.info("skip existing %s", run_id)
        return None
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = project_path(f"{out_root}models/configurations")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg_dir / f"{run_id}.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump({**model_cfg, "run": {"run_id": run_id, "split": split_name, "seed": seed}}, f, sort_keys=False)

    splits = split_frames(df_all, split_csv)
    log.info("=== %s | train %d / val %d / test %d", run_id, *(len(splits[k]) for k in ("train", "val", "test")))
    t = time.time()
    if model_cfg["type"] == "urlnet":
        from src.training.train_dl import train_urlnet

        out = train_urlnet(model_cfg, splits, run_dir, ckpt_dir, seed, run_id)
    elif model_cfg["type"] == "random_forest":
        from src.training.train_rf import train_random_forest

        out = train_random_forest(model_cfg, splits, run_dir, ckpt_dir, seed, run_id, feature_table)
    else:
        raise ValueError(model_cfg["type"])
    save_predictions(run_dir, "val", splits["val"], out["preds"]["val"])
    save_predictions(run_dir, "test", splits["test"], out["preds"]["test"])
    meta = {"run_id": run_id, "model": mname, "split_name": split_name, "split_type": split_type, "seed": seed}
    save_json(meta, run_dir / "run_meta.json")
    res = evaluate_run(run_dir, ckpt_dir, meta, eval_cfg)
    log.info("=== %s finished in %.0fs", run_id, time.time() - t)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="configs/experiment.yaml")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--split-types", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="model config overrides, e.g. train.epochs=3")
    ap.add_argument("--tag", default="", help="suffix for the model name (ablations)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-compare", action="store_true", help="do not rebuild comparison tables at the end")
    args = ap.parse_args()

    exp = load_config(args.experiment)
    data_cfg = load_config(exp["data_config"])
    out_root = exp.get("output_root", "")
    df_all = load_processed(data_cfg)
    models = args.models or exp["models"]
    feature_table = None
    if "random_forest" in models:
        from src.training.train_rf import lexical_feature_cache

        feature_table = lexical_feature_cache(data_cfg, df_all)
    plan = []
    for model_name in models:
        model_cfg = load_config(exp["model_configs"][model_name], parse_overrides(args.set))
        if exp.get("model_overrides", {}).get(model_name):
            from src.utils.common import deep_merge

            model_cfg = deep_merge(model_cfg, exp["model_overrides"][model_name])
        for split_type in args.split_types or exp["split_types"]:
            for seed in args.seeds or exp["seeds"]:
                plan.append((model_name, model_cfg, split_type, seed))
    log.info("planned runs: %d (%s)", len(plan), ", ".join(f"{m}/{s}/{sd}" for m, _, s, sd in plan))
    t_start, trained_secs = time.time(), []
    for k, (model_name, model_cfg, split_type, seed) in enumerate(plan, 1):
        log.info("[run %d/%d] %s | %s | seed %d", k, len(plan), model_name, split_type, seed)
        t = time.time()
        res = run_one(model_name, model_cfg, split_type, seed, data_cfg, df_all, exp["evaluation"], args.tag,
                      args.skip_existing, feature_table, out_root)
        if res is not None:
            trained_secs.append(time.time() - t)
        left = len(plan) - k
        eta = f"~{fmt_duration(left * sum(trained_secs) / len(trained_secs))}" if trained_secs and left else "n/a"
        log.info("[progress] %d/%d runs processed | elapsed %s | remaining %d (ETA %s, from mean run time so far)",
                 k, len(plan), fmt_duration(time.time() - t_start), left, eta if left else "0s")
    if not args.no_compare:
        from src.evaluation.compare import build_comparison

        build_comparison(exp)


if __name__ == "__main__":
    main()
