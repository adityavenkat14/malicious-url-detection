"""Streamlit interface for the malicious URL detection project.

Run from the project root:
    streamlit run app/streamlit_app.py

The FINAL answer shown to the user comes from one "main" model (``deployment.main_model`` in
configs/experiment.yaml, default: Model B). The other selected models are shown for comparison. The app only changes
how predictions are displayed: models, thresholds and the prediction code are the same as in the CLI.
"""
from __future__ import annotations

import html
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.data.sources.csv_import import read_any_csv, suggest_columns  # noqa: E402
from src.inference.external import run_external  # noqa: E402
from src.inference.predictor import Predictor, list_checkpoints  # noqa: E402
from src.inference.registry import parse_run_id  # noqa: E402
from src.utils.common import load_config, load_json  # noqa: E402

DISCLAIMER = ("**Important:** predictions are statistical estimates from models trained on limited, partly noisy "
              "public data. A *benign* prediction is **not** a guarantee that a URL is safe, and a *malicious* "
              "prediction is not proof of abuse. Do not visit suspicious URLs to check them.")
OPERATING_POINTS = {
    "val_fpr_0.01": "Low false-positive (≤1% FPR on validation)",
    "val_fpr_0.001": "Very low false-positive (≤0.1% FPR on validation)",
    "val_max_f1": "Balanced (max F1 on validation)",
    "default_0.5": "Default threshold 0.5",
}
MODEL_INFO = {  # letter, short name, one-line description
    "urlnet_pwcnn": ("B", "URLNet + per-word CNN",
                     "Proposed variant: URLNet, but each word's character-level embedding comes from a small CNN that "
                     "keeps the order of letters inside the word (A only sums them). +24,800 parameters."),
    "urlnet_baseline": ("A", "URLNet",
                        "Re-implementation of URLNet (Le et al., 2018): one CNN reads the URL character by character, "
                        "another word by word; the two views are combined by a small classifier."),
    "random_forest": ("C", "Random Forest",
                      "Baseline: 300 decision trees voting on 44 hand-made counts (length, dots, digits, symbols, "
                      "suspicious words, ...). Fast and simple, but it only sees counts, not the text itself."),
}
EXAMPLES = {
    "Benign: wikipedia.org/": "https://www.wikipedia.org/",
    "Benign: microsoft.com/en-us/windows": "https://www.microsoft.com/en-us/windows",
    "Suspicious (synthetic)": "http://secure-account-verification.example/login?session=12345",
}
CSS = """
<style>
.verdict {border-radius: 14px; padding: 18px 24px 14px 24px; margin: 6px 0 10px 0; border: 1px solid; color: #101828;}
.verdict.mal {background: #fdecec; border-color: #eba7a2;}
.verdict.ben {background: #e9f6ee; border-color: #9fd3b1;}
.verdict.inv {background: #f2f4f7; border-color: #d0d5dd;}
.verdict.inv .label {color: #475467;}
.verdict.inv .gauge .fill {background: #98a2b3;}
.verdict .kicker {font-size: 0.78rem; letter-spacing: .06em; text-transform: uppercase; color: #475467;}
.verdict .label {font-size: 2.1rem; font-weight: 750; line-height: 1.15; margin: 4px 0 6px 0;}
.verdict.mal .label {color: #b42318;}
.verdict.ben .label {color: #17753a;}
.verdict .detail {font-size: 0.95rem; color: #344054;}
.gauge {position: relative; height: 12px; background: #dfe3e8; border-radius: 6px; margin: 14px 0 4px 0;}
.gauge .fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px;}
.verdict.mal .gauge .fill {background: #d92d20;}
.verdict.ben .gauge .fill {background: #2e9e57;}
.gauge .thr {position: absolute; top: -6px; bottom: -6px; width: 3px; background: #101828; border-radius: 2px;}
.gauge-scale {display: flex; justify-content: space-between; font-size: 0.75rem; color: #667085;}
.main-badge {display: inline-block; background: #fff4cc; color: #7a5b00; border: 1px solid #f0d47a;
             border-radius: 999px; padding: 1px 10px; font-size: 0.78rem; font-weight: 600;}
</style>
"""
FINAL_BG = "background-color: #fff8db"
MAL_STYLE = "background-color: #fde3e1; color: #b42318; font-weight: 600"
BEN_STYLE = "background-color: #e3f4e8; color: #17753a; font-weight: 600"
INV_STYLE = "background-color: #f2f4f7; color: #475467; font-style: italic"
INVALID = "invalid input"

st.set_page_config(page_title="URLGuard-Net", page_icon="🛡️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def load_predictor(path: str) -> Predictor:
    return Predictor(path)


def read_upload(up) -> pd.DataFrame | None:
    """Read an uploaded delimited file with the same reader as the CLI; show a message instead of crashing."""
    if up is None:
        return None
    try:
        df = read_any_csv(up, name=up.name)
    except (ValueError, pd.errors.ParserError) as e:
        st.error(f"Could not read the file: {e}")
        return None
    if df.empty:
        st.warning("The file has a header but no data rows.")
        return None
    return df


def info(run_id: str) -> tuple[str, str, str, int | None]:
    d = parse_run_id(run_id)
    letter, name, _ = MODEL_INFO.get(d["model"], ("?", d["model"], ""))
    return letter, name, d["split_type"], d["seed"]


def full_label(run_id: str) -> str:
    letter, name, split, seed = info(run_id)
    return f"{letter}: {name} — {split} split, seed {seed}"


def col_label(run_id: str) -> str:
    letter, name, split, seed = info(run_id)
    return f"{letter}: {name} [{split}, seed {seed}]"


def verdict_word(pred: int) -> str:
    return "malicious" if pred else "benign"


def color_prediction(v) -> str:
    v = str(v).lower()
    return MAL_STYLE if v.startswith("malicious") else BEN_STYLE if v.startswith("benign") else \
        INV_STYLE if v == INVALID else ""


def verdict_card(run_id: str, score: float, thr: float, pred: int, op: str, valid: bool = True) -> None:
    if not valid:
        cls, word, icon = "inv", "NOT A VALID URL", "⚪"
        rel = "(raw score, not meaningful) vs"
    else:
        cls, word, icon = ("mal", "MALICIOUS", "⚠️") if pred else ("ben", "BENIGN", "✅")
        rel = "at or above" if score >= thr else "below"
    st.markdown(f"""
<div class="verdict {cls}">
  <div class="kicker">Final answer &middot; {html.escape(full_label(run_id))}</div>
  <div class="label">{icon} {word}</div>
  <div class="detail">Score <b>{score:.3f}</b> is {rel} this model's threshold <b>{thr:.3f}</b>
      ({html.escape(OPERATING_POINTS.get(op, op))}).</div>
  <div class="gauge"><div class="fill" style="width:{100 * min(max(score, 0.0), 1.0):.1f}%"></div>
       <div class="thr" style="left:calc({100 * min(max(thr, 0.0), 1.0):.1f}% - 1px)"></div></div>
  <div class="gauge-scale"><span>0 &middot; benign side</span><span>black line = threshold</span>
       <span>malicious side &middot; 1</span></div>
</div>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- sidebar
exp = load_config(ROOT / "configs" / "experiment.yaml")
dep = exp.get("deployment", {})
dep_split, main_model, main_seed = dep.get("split_type", "domain"), dep.get("main_model", "urlnet_pwcnn"), dep.get("main_seed", 42)
ckpts = list_checkpoints(ROOT / "models" / "checkpoints")

with st.sidebar:
    st.header("⚙️ Models")
    if not ckpts:
        st.error("No trained checkpoints in models/checkpoints/. Run `python train.py` first.")
        st.stop()
    default = [p for p in ckpts if f"__{dep_split}__seed{main_seed}" in p.name] or ckpts[:1]
    order = {m: i for i, m in enumerate(("urlnet_pwcnn", "urlnet_baseline", "random_forest"))}
    default = sorted(default, key=lambda p: order.get(parse_run_id(p.name)["model"], 9))
    chosen = st.multiselect("Models to run", ckpts, default=default, format_func=lambda p: full_label(p.name))
    if not chosen:
        st.info("Select at least one model.")
        st.stop()
    preferred = [p for p in chosen if p.name == f"{main_model}__{dep_split}__seed{main_seed}"] or \
                [p for p in chosen if parse_run_id(p.name)["model"] == main_model] or chosen[:1]
    main_path = st.selectbox("★ Final answer from", chosen, index=chosen.index(preferred[0]),
                             format_func=lambda p: full_label(p.name),
                             help="Its verdict is shown as the final answer; the other models are shown for comparison.")
    op = st.selectbox("Operating point (threshold chosen on validation data)", list(OPERATING_POINTS),
                      format_func=lambda k: OPERATING_POINTS[k])
    st.caption("Thresholds come from each model's own validation split and are never tuned on uploaded data.")
    predictors = [load_predictor(str(p)) for p in chosen]
    main_id = Path(main_path).name
    for p in sorted(predictors, key=lambda p: p.run_id != main_id):
        star = "★ " if p.run_id == main_id else ""
        try:
            st.markdown(f"{star}**{html.escape(full_label(p.run_id))}**  \nthreshold `{p.threshold(op):.4f}`")
        except KeyError:
            st.markdown(f"{star}**{html.escape(full_label(p.run_id))}**  \noperating point not available")
    with st.expander("About the three models"):
        for m, (letter, name, desc) in MODEL_INFO.items():
            st.markdown(f"**{letter}: {name}** — {desc}")

main_pred = next(p for p in predictors if p.run_id == main_id)
others = [p for p in predictors if p.run_id != main_id]

# ----------------------------------------------------------------------------------------------- header
st.title("🛡️ URLGuard-Net")
st.markdown(f"Malicious URL detection from the URL text alone. Final answers come from "
            f"<span class='main-badge'>★ {html.escape(full_label(main_id))}</span>; "
            f"{'the other selected models are shown for comparison.' if others else 'no comparison models selected.'}",
            unsafe_allow_html=True)
st.warning(DISCLAIMER)

tab_single, tab_batch, tab_eval, tab_cmp = st.tabs(["🔍 Check a URL", "📄 Batch CSV", "🧪 Evaluate labelled CSV",
                                                    "📊 Model comparison"])

# ----------------------------------------------------------------------------------------------- single URL
with tab_single:
    def _set_url(u: str) -> None:
        st.session_state["url_input"] = u

    ex_cols = st.columns([1.1] + [1.6] * len(EXAMPLES))
    ex_cols[0].markdown("<div style='padding-top:6px'>Try an example:</div>", unsafe_allow_html=True)
    for c, (label, u) in zip(ex_cols[1:], EXAMPLES.items()):
        c.button(label, on_click=_set_url, args=(u,), width="stretch")
    url = st.text_input("URL to check", key="url_input", placeholder="https://example.com/path?query=1").strip()
    if not url:
        st.info("Type or paste a URL above (it is only analysed as text; nothing is visited).")
    else:
        res = {p.run_id: p.predict([url], op) for p in predictors}
        r_main = res[main_id]
        flags = r_main["flags"][0]
        verdict_card(main_id, float(r_main["prob_malicious"][0]), float(r_main["threshold"]), int(r_main["pred_label"][0]),
                     op, valid=flags["url_valid"])
        if not flags["url_valid"]:
            st.info(f"Input did not pass URL validation ({flags['invalid_reason']}). No final verdict is given; the "
                    "models' raw scores below are shown for transparency only and are not meaningful.")
        if flags["scheme_added"]:
            st.info("No scheme was given, so `http://` was prepended before scoring (as in training).")
        if others and flags["url_valid"]:
            final = int(r_main["pred_label"][0])
            agree = 1 + sum(int(res[p.run_id]["pred_label"][0]) == final for p in others)
            parts = [f"**{info(p.run_id)[0]}** says {verdict_word(int(res[p.run_id]['pred_label'][0]))} "
                     f"({float(res[p.run_id]['prob_malicious'][0]):.3f})" for p in others]
            st.markdown(f"**{agree} of {len(predictors)}** selected models agree with the final answer. "
                        f"Other models: {'; '.join(parts)}.")
        rows = []
        for p in sorted(predictors, key=lambda p: p.run_id != main_id):
            r = res[p.run_id]
            rows.append({"": "★ final" if p.run_id == main_id else "", "model": full_label(p.run_id),
                         "prediction": verdict_word(int(r["pred_label"][0])) if flags["url_valid"] else INVALID,
                         "score": round(float(r["prob_malicious"][0]), 4), "threshold": round(float(r["threshold"]), 4),
                         "score − threshold": round(float(r["prob_malicious"][0]) - float(r["threshold"]), 4)})
        table = pd.DataFrame(rows)
        styled = (table.style
                  .apply(lambda row: [FINAL_BG + "; font-weight: 600" if row[""] else ""] * len(row), axis=1)
                  .map(color_prediction, subset=["prediction"])
                  .format({"score": "{:.4f}", "threshold": "{:.4f}", "score − threshold": "{:+.4f}"}))
        st.markdown("##### All selected models")
        st.dataframe(styled, width="stretch", hide_index=True)
        st.caption(f"Normalized URL seen by the models: `{r_main['normalized_url'][0]}`. The score is the model's "
                   "output, not a calibrated probability of harm; each model has its own threshold, so the same score "
                   "can mean different things for different models.")

# ----------------------------------------------------------------------------------------------- batch CSV
with tab_batch:
    up = st.file_uploader("CSV with a column of URLs", type=["csv", "tsv", "txt"], key="batch")
    df = read_upload(up)
    if df is not None:
        sug = suggest_columns(df)
        cols = list(df.columns)
        url_col = st.selectbox("URL column", cols, index=cols.index(sug["url_candidates"][0]) if sug["url_candidates"] else 0)
        sig = (getattr(up, "file_id", up.name), url_col, op, tuple(p.run_id for p in predictors), main_id)
        if st.button("Run predictions", key="run_batch", type="primary"):
            with st.spinner(f"Scoring {len(df):,} URLs..."):
                urls = df[url_col].tolist()
                res = {p.run_id: p.predict(urls, op) for p in predictors}
            r_main = res[main_id]
            letter = info(main_id)[0]
            out = df.copy()
            out[f"★ Final verdict ({letter})"] = [verdict_word(v) if f["url_valid"] else INVALID
                                                 for v, f in zip(r_main["pred_label"], r_main["flags"])]
            out[f"★ Final score ({letter})"] = r_main["prob_malicious"].round(4)
            out["final_model"] = main_id
            out["url_valid"] = [f["url_valid"] for f in r_main["flags"]]  # invalid strings are scored but flagged
            out["invalid_reason"] = [f["invalid_reason"] for f in r_main["flags"]]
            for p in others:
                out[f"{col_label(p.run_id)} prediction"] = [verdict_word(v) for v in res[p.run_id]["pred_label"]]
                out[f"{col_label(p.run_id)} score"] = res[p.run_id]["prob_malicious"].round(4)
            all_preds = pd.DataFrame({rid: r["pred_label"] for rid, r in res.items()})[out["url_valid"].to_numpy()]
            st.session_state["batch_result"] = (sig, out, int((all_preds.nunique(axis=1) > 1).sum()))
        stored = st.session_state.get("batch_result")
        if stored and stored[0] == sig:
            _, out, n_disagree = stored
            letter = info(main_id)[0]
            fv = out[f"★ Final verdict ({letter})"]
            m = st.columns(5)
            m[0].metric("URLs scored", f"{len(out):,}")
            m[1].metric(f"Final: malicious ({letter})", f"{int((fv == 'malicious').sum()):,}")
            m[2].metric(f"Final: benign ({letter})", f"{int((fv == 'benign').sum()):,}")
            m[3].metric("Invalid inputs", f"{int((~out['url_valid']).sum()):,}")
            m[4].metric("Models disagree", f"{n_disagree:,}" if others else "—",
                        help="Valid URLs where the selected models do not all give the same verdict.")
            n_bad = int((~out["url_valid"]).sum())
            if n_bad:
                st.info(f"{n_bad} row(s) did not pass URL validation; they were scored as raw strings "
                        "(see the url_valid / invalid_reason columns). Their scores are not meaningful.")
            final_cols = [c for c in out.columns if c.startswith("★ Final")]
            pred_cols = [c for c in out.columns if c.endswith(" prediction") or c.startswith("★ Final verdict")]
            shown = out.head(500)
            styled = (shown.style.map(color_prediction, subset=pred_cols)
                      .map(lambda _: FINAL_BG, subset=[c for c in final_cols if c not in pred_cols]))
            st.dataframe(styled, width="stretch", hide_index=True)
            if len(out) > 500:
                st.caption(f"Showing the first 500 of {len(out):,} rows; the download contains all rows.")
            st.download_button("⬇️ Download predictions CSV", out.to_csv(index=False).encode("utf-8-sig"),  # BOM: Excel shows ★ correctly
                               file_name="url_predictions.csv", mime="text/csv", on_click="ignore")

# ----------------------------------------------------------------------------------------------- evaluation
with tab_eval:
    st.markdown("Upload a CSV **with ground-truth labels**. You must state what each label value means; "
                "nothing is guessed. Thresholds are not re-tuned on this file.")
    up2 = st.file_uploader("Labelled CSV", type=["csv", "tsv", "txt"], key="eval")
    df = read_upload(up2)
    if df is not None:
        sug = suggest_columns(df)
        cols = list(df.columns)
        c1, c2 = st.columns(2)
        url_col = c1.selectbox("URL column", cols, index=cols.index(sug["url_candidates"][0]) if sug["url_candidates"] else 0,
                               key="eval_url")
        if sug["label_candidates"]:
            lab_default = cols.index(sug["label_candidates"][0])
        else:  # no recognised label name: default to the first column that is not the chosen URL column (user can change it)
            lab_default = next((i for i, c in enumerate(cols) if c != url_col), 0)
        lab_col = c2.selectbox("Label column", cols, index=lab_default, key="eval_lab")
        values = sorted(df[lab_col].astype(str).str.strip().str.lower().unique())[:30]
        st.write("Map every label value:")
        mapping = {}
        mcols = st.columns(min(len(values), 4) or 1)
        for i, v in enumerate(values):
            choice = mcols[i % len(mcols)].selectbox(f"`{v}` means", ["— choose —", "malicious", "benign", "ignore row"],
                                                     key=f"map_{v}")
            if choice in ("malicious", "benign"):
                mapping[v] = 1 if choice == "malicious" else 0
        ready = all(st.session_state.get(f"map_{v}") not in (None, "— choose —") for v in values)
        is_demo = st.checkbox("This is a demo / functional test: save outputs to `demo/outputs/` "
                              "(not `reports/external/`)", key="eval_demo")
        sig = (getattr(up2, "file_id", up2.name), url_col, lab_col, tuple(sorted(mapping.items())), op,
               tuple(p.run_id for p in predictors), main_id)
        if st.button("Evaluate", disabled=not ready, type="primary"):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = (ROOT / "demo" / "outputs" / f"app_eval_DEMO_{stamp}") if is_demo else \
                (ROOT / "reports" / "external" / f"app_upload_{stamp}")
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_dir / "uploaded_input.csv"
            df.to_csv(tmp, index=False)
            with st.spinner("Evaluating..."):
                summary = run_external(tmp, url_col, lab_col, mapping, [Path(p.ckpt_dir) for p in predictors], [op], out_dir)
            n_lab = int(df[lab_col].astype(str).str.strip().str.lower().map(mapping).notna().sum())
            st.session_state["eval_result"] = (sig, summary, out_dir, n_lab)
        stored = st.session_state.get("eval_result")
        if stored and stored[0] == sig:
            _, summary, out_dir, n_lab = stored
            if n_lab < 100:
                st.warning(f"Only {n_lab} labelled rows: this is a functional check of the interface. Metrics on so "
                           "few rows are not meaningful and must not be reported as results.")
            rows = []
            for rid, m in sorted(summary["models"].items(), key=lambda kv: kv[0] != main_id):
                met = m["operating_points"][op].get("metrics", {})
                rows.append({"": "★ final" if rid == main_id else "", "model": full_label(rid),
                             **{k: met.get(k) for k in ("tp", "fp", "tn", "fn", "accuracy", "precision",
                                                        "recall", "f1", "fpr")},
                             **m.get("threshold_free", {})})
            table = pd.DataFrame(rows)
            st.dataframe(table.style.apply(lambda row: [FINAL_BG + "; font-weight: 600" if row[""] else ""] * len(row),
                                           axis=1), width="stretch", hide_index=True)
            st.caption("tp/fp/tn/fn = true/false positives/negatives (malicious = positive); recall = share of malicious "
                       "URLs caught; fpr = share of benign URLs wrongly flagged; F1 is empty when it is undefined "
                       "(no predicted or actual positives).")
            if summary.get("rows_with_unmapped_or_missing_label"):
                st.info(f"{summary['rows_with_unmapped_or_missing_label']} rows were excluded from metrics "
                        "(ignored or missing labels) but kept in the predictions file.")
            figs = sorted((out_dir / "figures").glob("*.png"))
            for i in range(0, len(figs), 3):
                cs = st.columns(3)
                for c, f in zip(cs, figs[i:i + 3]):
                    c.image(str(f))
            st.download_button("⬇️ Download predictions CSV", (out_dir / "predictions.csv").read_bytes(),
                               file_name="evaluation_predictions.csv", mime="text/csv", on_click="ignore")
            st.caption(f"Saved to {out_dir.relative_to(ROOT)}")

# ----------------------------------------------------------------------------------------------- comparison
with tab_cmp:
    st.subheader("The three models")
    cs = st.columns(3)
    for c, (m, (letter, name, desc)) in zip(cs, MODEL_INFO.items()):
        with c.container(border=True):
            badge = " <span class='main-badge'>★ final answer in this app</span>" if parse_run_id(main_id)["model"] == m else ""
            st.markdown(f"**{letter}: {name}**{badge}", unsafe_allow_html=True)
            st.caption(desc)
    st.info("B is the model proposed in this project and gives the app's final answer. Its average advantage over A "
            "on the internal tests is small and **not statistically established**; see reports/model_comparison.md.")
    md = ROOT / "reports" / "tables" / "comparison_summary.md"
    if md.exists():
        st.markdown(md.read_text(encoding="utf-8"))
    else:
        st.info("No comparison yet - run `python train.py` (or `python evaluate.py compare`).")
    figs = sorted((ROOT / "reports" / "figures").glob("*.png"))
    if figs:
        st.subheader("Figures")
        pick = st.multiselect("Show figures", [f.name for f in figs], default=[f.name for f in figs if f.name.startswith("roc_")][:3])
        cs = st.columns(3)
        for i, name in enumerate(pick):
            cs[i % 3].image(str(ROOT / "reports" / "figures" / name), caption=name)
    st.subheader("Per-run confusion matrices")
    run_dirs = sorted(p for p in (ROOT / "reports" / "runs").glob("*") if (p / "metrics.json").exists())
    if run_dirs:
        rd = st.selectbox("Run", run_dirs, format_func=lambda p: p.name)
        m = load_json(rd / "metrics.json")
        cs = st.columns(3)
        for c, opn in zip(cs, ("default_0.5", "val_fpr_0.01", "val_fpr_0.001")):
            f = rd / "figures" / f"confusion_test_{opn}.png"
            if f.exists():
                c.image(str(f), caption=opn)
        st.json({k: {kk: v.get("test", {}).get(kk) for kk in ("tpr", "fpr", "precision", "f1")}
                 for k, v in m["operating_points"].items()}, expanded=False)
