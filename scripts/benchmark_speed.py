"""Measure training throughput (samples/s) of URLNet variants on real URL strings (labels random).

    python scripts/benchmark_speed.py --n 3000 --threads 4
Used only to plan compute budgets; prints numbers, writes nothing.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.data.sources import phishtank  # noqa: E402
from src.models.urlnet import build_urlnet  # noqa: E402
from src.preprocessing.tokenization import URLNetVocab  # noqa: E402
from src.training.torch_data import Collate  # noqa: E402
from src.utils.common import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
urls = phishtank.load(phishtank.latest_raw_file())["url_original"].sample(args.n, random_state=0).tolist()
v = URLNetVocab().fit(urls)
enc = v.encode_many(urls)
print("mean chars", np.mean([len(e[0]) for e in enc]), "mean words", np.mean([len(e[1]) for e in enc]))
for name, fixed in (("urlnet_baseline", False), ("urlnet_baseline", True), ("urlnet_pwcnn", False)):
    cfg = load_config(f"configs/models/{name}.yaml")
    cfg["model"]["masked_pooling"] = not fixed
    m = build_urlnet(cfg["model"], v.n_chars, v.n_words)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    col = Collate(fixed_length=fixed)
    t = time.time()
    n = 0
    for i in range(0, min(len(enc), 128 * 12), 128):
        b = col([(e, np.random.randint(2)) for e in enc[i:i + 128]])
        loss = torch.nn.functional.cross_entropy(m(b), b["labels"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        n += len(b["labels"])
    print(f"{name:16s} fixed_padding={fixed!s:5s} {n / (time.time() - t):7.0f} samples/s")
