"""Find trained checkpoints by model name / split type / seed."""
from __future__ import annotations

from pathlib import Path

from src.inference.predictor import is_ready_checkpoint, list_checkpoints
from src.utils.common import project_path


def parse_run_id(run_id: str) -> dict:
    parts = run_id.split("__")
    if len(parts) != 3:
        return {"model": run_id, "split_type": "", "seed": None}
    return {"model": parts[0], "split_type": parts[1], "seed": int(parts[2].replace("seed", ""))}


def deployed_checkpoints(exp: dict, models: list[str] | None = None, split_type: str | None = None,
                         seeds: list[int] | None = None, root: str = "models/checkpoints") -> list[Path]:
    split_type = split_type or exp.get("deployment", {}).get("split_type", "domain")
    models = models or exp["models"]
    seeds = seeds or exp["seeds"]
    out = []
    for m in models:
        for s in seeds:
            p = project_path(root) / f"{m}__{split_type}__seed{s}"
            if is_ready_checkpoint(p):
                out.append(p)
    return out


def resolve_checkpoints(spec: list[str] | None, exp: dict) -> list[Path]:
    """spec items may be run_ids, checkpoint paths, model names (-> deployed seeds) or 'all'."""
    if not spec:
        return deployed_checkpoints(exp)
    out = []
    for s in spec:
        p = project_path(s)
        if p.is_dir():
            out.append(p)
        elif (project_path("models/checkpoints") / s).is_dir():
            out.append(project_path("models/checkpoints") / s)
        elif s == "all":
            out.extend(list_checkpoints())
        else:
            found = deployed_checkpoints(exp, models=[s])
            if not found:
                raise FileNotFoundError(f"No checkpoint matches {s!r}")
            out.extend(found)
    return out
