# Demo files — FUNCTIONAL DEMONSTRATION ONLY

Nothing in this folder is research data, and nothing here is read by training or evaluation code.

* `batch_demo.csv`: 10 hand-written URLs for the **Batch CSV** tab: well-known benign sites, **synthetic**
  suspicious-looking URLs on reserved domains/IPs (`.example`, `192.0.2.0/24`, which cannot resolve to real sites),
  and invalid inputs.
* `labelled_demo.csv`: 8 hand-written URLs with **labels I assigned for the demo** (`legit` / `phish`), used for the
  **Evaluate labelled CSV** tab. The "phish" rows are synthetic and were never observed as real phishing. Metrics
  computed on this file only show that the interface works. **They are not research results and must not be
  reported as such.**
* `DEMO_GUIDE.md`: step-by-step script for presenting the app yourself, with the expected outputs.
* `outputs/`: what the app produced during the demo (batch predictions CSV, evaluation output). Tick
  "This is a demo / functional test" in the app's *Evaluate* tab and its output is written here
  (`app_eval_DEMO_<time>/`) instead of `reports/external/`, so demo runs are never mixed with the professor's
  external-dataset results.

Do not visit any of the suspicious-looking URLs; they are only strings used as model input.
