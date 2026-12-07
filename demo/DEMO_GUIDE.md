# How to demonstrate URLGuard-Net yourself (about 10 minutes)

Everything below was executed in a rehearsal on 2026-12-05; the numbers are what you should see with the default
settings: models trained on the domain split, seed 42; operating point "Low false-positive ≤1% FPR"; final answer
from **Model B**. Nothing in the demo retrains a model or touches the research data. **All demo inputs are synthetic
or well-known sites; demo metrics are not results.**

## 0. Start (1 min)

```powershell
cd C:\Users\DELL\OneDrive\Documents\ChatGPT\malicious-url-detection
streamlit run app/streamlit_app.py
```

The browser opens http://localhost:8501. The first load takes 20–30 s (PyTorch and the three models load).

**Say:** "The sidebar has loaded three trained models. **B**, my URLNet with a per-word character CNN, is my main
model: its verdict is the **final answer** (★). **A** is the original URLNet and **C** is a Random Forest baseline;
they're shown for comparison. Each model has its own decision threshold, chosen on validation data and never tuned on
what I upload: B 0.832, A 0.959, C 0.656."

Point out the yellow disclaimer: a prediction is a model output, not a guarantee that a site is safe or unsafe.
(The "★ Final answer from" box in the sidebar lets you switch the main model, but keep B for the demo.)

## 1. Check a URL (3 min): tab "🔍 Check a URL"

Use the example buttons or type a string and press Enter. Never open the suspicious one in a browser; it's only a
string.

| Input | ★ Final (B) | A: URLNet | C: RF |
|---|---|---|---|
| button **Benign: wikipedia.org/** | ✅ BENIGN 0.014 | benign 0.008 | benign 0.106 |
| button **Benign: microsoft.com/en-us/windows** | ✅ BENIGN 0.000 | benign 0.208 | benign 0.038 |
| button **Suspicious (synthetic)** | ⚠️ MALICIOUS 0.878 | malicious 0.975 | benign 0.249 |
| `https://www.icici.bank.in/` (real bank, new domain) | ✅ BENIGN 0.283 | benign 0.379 | **malicious 0.689** |
| `https://www.google.com` (no trailing slash) | ✅ BENIGN 0.741 | benign 0.820 | **malicious 0.901** |

**Explain the result card:** the big coloured box is B's final answer. The bar shows B's score from 0 to 1, and the
black line is B's threshold: score past the line means malicious. Below the card: how many models agree, then a
table with every model's score and threshold; the "score − threshold" column shows how close each call was.

**Explain why the models disagree:** C only counts things like length, dots, digits and keywords. A and B read the
characters and words themselves (`secure`, `account`, `verification`, `login`), so they recognise phishing wording
that C misses. On the other hand, C wrongly flags the genuine ICICI bank site (a domain format never seen in
training) and google.com without a slash, while B gets both right.

**Show a limitation honestly:** google.com without a slash still gets a fairly high score from B (0.741, just under
0.832). In the training data, homepages written without a trailing slash are almost always phishing (8.3% of phishing
URLs vs 0.08% of benign ones), so the models learned a shortcut. "That's why I test on an independent dataset."

Also type `not a url at all`: you get a grey **NOT A VALID URL** card and no verdict.

## 2. Batch CSV (2 min): tab "📄 Batch CSV"

1. Upload `demo/batch_demo.csv` (10 rows: benign sites, synthetic suspicious URLs, invalid inputs).
2. The **URL column** is detected automatically (`url`, not `id` or `note`).
3. Click **Run predictions**. Summary cards: **10 scored, final malicious 1, final benign 7, invalid inputs 2,
   models disagree on 6**.
4. In the table, the **★ Final verdict (B)** column is colour-coded (red / green / grey "invalid input") and B's
   score is highlighted; A's and C's verdicts follow for comparison.
5. Click **⬇️ Download predictions CSV**: `url_predictions.csv`, which opens correctly in Excel. The table stays on
   screen.

**Say:** invalid rows are *flagged, never silently dropped*, and get no verdict.

## 3. Model comparison (2 min): tab "📊 Model comparison"

* The three cards at the top describe A, B and C; B is marked "★ final answer in this app".
* **A (URLNet):** two CNNs over the URL, one over characters and one over words (each word's embedding plus the
  *sum* of its character embeddings), combined by a classifier.
* **B:** identical to A, except that each word's character-level embedding is built by a *small CNN over the word's
  characters*, which keeps letter order inside the word. +24,800 parameters.
* **C:** Random Forest (300 trees) on 44 counted features; fast and simple.
* **Metrics** (internal test sets, mean ± std over 3 trained copies):
  * ROC-AUC: how well scores rank malicious above benign (1.0 = perfect).
  * PR-AUC: the same, focused on the malicious class.
  * TPR @ val-FPR 1%: share of phishing caught when the threshold allows about 1% false alarms.
  * test FPR there: false-alarm rate actually observed.
  * Precision: share of alerts that were truly malicious.
* **Say exactly:** "B is my proposed model and gives the app's final answer. Its average is slightly higher than A's
  on the random and domain splits, but the difference is within run-to-run variation and **not statistically
  established**; on the temporal split it isn't better. So I don't claim B is superior. I'll report all three
  models on the external dataset."
* Scroll down for ROC curves and per-run confusion matrices.

## 4. Labelled evaluation (2 min): tab "🧪 Evaluate labelled CSV"

1. Upload `demo/labelled_demo.csv` (8 rows; labels `legit`/`phish` **assigned by me for the demo**; the
   phishing rows are synthetic).
2. URL column = `url`, label column = `demo_label`. Map `legit` → *benign* and `phish` → *malicious*.
   **Evaluate** stays disabled until every value is mapped, because labels are never guessed.
3. **Tick "This is a demo / functional test"**, so the output goes to `demo/outputs/` and not
   `reports/external/`.
4. Click **Evaluate**. A yellow box warns that 8 rows is only a functional check. The table lists B first (★,
   highlighted): A and B accuracy 0.75; RF 0.125, with F1 empty because it has no true positives. Confusion
   matrices, ROC/PR curves and a download button follow.
5. **Say:** "These numbers mean nothing scientifically; this only shows the evaluation interface works."

## 5. Wrap up (30 s)

"For the professor's dataset I'll run the same evaluation from the command line, with frozen models and thresholds,
and report all three models:"

```powershell
python evaluate.py inspect --csv data/external_test/<file>.csv
python evaluate.py external --csv data/external_test/<file>.csv --url-column <col> --label-column <col> --label-map "<value>=malicious,<value>=benign"
```

Stop the app with `Ctrl+C` in the terminal.
