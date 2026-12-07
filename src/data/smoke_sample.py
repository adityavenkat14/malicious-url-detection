"""Generate a tiny, clearly SYNTHETIC labelled URL sample for end-to-end smoke tests.

These URLs are fabricated from templates on reserved TLDs (.example / .test, RFC 2606).
They are NOT real data, are trivially separable, and must never be used to report results.
"""
from __future__ import annotations

import random

import pandas as pd

from src.utils.common import project_path

BENIGN_WORDS = ["news", "blog", "recipes", "garden", "travel", "music", "science", "library", "sports", "weather",
                "history", "health", "photo", "museum", "school", "forum", "docs", "shop", "events", "jobs"]
LURE_WORDS = ["secure", "login", "verify", "account", "update", "billing", "confirm", "wallet", "support", "unlock"]


def generate(n_benign: int = 900, n_malicious: int = 450, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n_benign):
        w1, w2, w3 = rng.sample(BENIGN_WORDS, 3)
        host = f"www.{w1}-{w2}{rng.randint(1, 60)}.example"
        path = rng.choice([f"/{w3}/{rng.randint(2015, 2026)}/{w1}-{w2}-{rng.randint(1, 999)}.html",
                           f"/{w3}/", f"/{w1}?page={rng.randint(1, 30)}", f"/category/{w2}/{w3}"])
        rows.append({"url": f"https://{host}{path}", "label": "benign",
                     "time": f"20{rng.randint(23, 26)}-{rng.randint(1, 12):02d}-15"})
    for i in range(n_malicious):
        a, b = rng.sample(LURE_WORDS, 2)
        host = rng.choice([f"{a}-{b}-{rng.randint(100, 999)}.test", f"{rng.randint(10, 250)}.{rng.randint(0, 255)}.{rng.randint(0, 255)}.{rng.randint(1, 254)}",
                           f"{a}.{b}{rng.randint(1, 99)}-portal.test"])
        path = rng.choice([f"/{a}/{b}.php?id={rng.randint(10000, 99999)}&session={rng.getrandbits(40):x}",
                           f"/wp-content/{a}/index.html", f"/{b}/{a}/signin?token={rng.getrandbits(32):x}"])
        rows.append({"url": f"{rng.choice(['http', 'https'])}://{host}{path}", "label": "malicious",
                     "time": f"20{rng.randint(23, 26)}-{rng.randint(1, 12):02d}-15"})
    rng.shuffle(rows)
    return pd.DataFrame(rows)


def write_smoke_sample(cfg: dict) -> None:
    spec = cfg["sources"]["custom_csv"][0]
    path = project_path(spec["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(path, index=False)
