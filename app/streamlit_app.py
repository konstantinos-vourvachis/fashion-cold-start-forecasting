"""Buyer dashboard: pick an unseen product, see similar history, 12-week forecast with intervals, and a buy quantity.

Run:  streamlit run app/streamlit_app.py            (uses reports/app_artifacts from `make reproduce`)
      FCS_REPORTS=reports_smoke streamlit run ...   (offline demo artefacts from `make demo`)
      FCS_HIDE_IMAGES=1 hides product photos (used for screenshots)
All sales are SIMULATED; product images are shown only if present in the local cache.
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fcs.buying import CostAssumptions, buy_quantity, expected_profit  # noqa: E402

REPORTS = ROOT / os.environ.get("FCS_REPORTS", "reports")
ART = REPORTS / "app_artifacts"
st.set_page_config(page_title="Fashion cold-start forecasting", layout="wide")


@st.cache_data
def load():
    meta = json.loads((ART / "meta.json").read_text())
    return (pd.read_parquet(ART / "products.parquet"), pd.read_parquet(ART / "forecasts.parquet"), pd.read_parquet(ART / "neighbours.parquet"),
            json.loads((ART / "cum_resid_quantiles.json").read_text()), meta, pd.read_csv(REPORTS / "model_comparison.csv"))


def image_of(pid: int, meta: dict):
    if os.environ.get("FCS_HIDE_IMAGES"):  # used for committed screenshots: no third-party product photos
        return None
    for p in (Path(meta["image_dir"]) / f"{pid}.img",):
        if p.exists():
            return Image.open(io.BytesIO(p.read_bytes()))
    return None


if not ART.exists():
    st.error(f"No artefacts in {ART}. Run `make demo` (offline) or `make reproduce` first.")
    st.stop()
prods, fc, nb, cq, meta, comp = load()
kind = "REAL catalogue + SIMULATED sales" if meta["data_kind"] == "hf" else "FULLY SYNTHETIC demo data"
st.title("Fashion cold-start demand forecasting")
st.warning(f"Data: **{kind}**. Sales are simulated; units are simulated units. Not real retail performance.")

with st.sidebar:
    st.header("Select an unseen product")
    types = ["(all)"] + sorted(prods["article_type"].unique())
    t = st.selectbox("Article type", types)
    pool = prods if t == "(all)" else prods[prods["article_type"] == t]
    pid = st.selectbox("Product id", pool["product_id"].tolist(), format_func=lambda x: f"{x} - {pool.set_index('product_id').loc[x, 'article_type']}")
    models = sorted(fc["model"].unique())
    best = cq["best_model"]
    model = st.selectbox("Forecast model", models, index=models.index(best))
    st.header("Cost assumptions (illustrative)")
    price = st.number_input("Selling price", 1.0, 1000.0, 100.0)
    cost = st.number_input("Unit cost", 1.0, 1000.0, 55.0)
    salv = st.number_input("Clearance value", 0.0, 1000.0, 30.0)

row = prods[prods["product_id"] == pid].iloc[0]
f = fc[(fc["product_id"] == pid) & (fc["model"] == model)].sort_values("week")
tab1, tab2, tab3, tab4 = st.tabs(["Product & forecast", "Similar products", "Model comparison", "Buying quantity"])

with tab1:
    c1, c2 = st.columns([1, 3])
    with c1:
        im = image_of(pid, meta)
        if im:
            st.image(im, width=200)
        else:
            st.info("Image not available locally (product photos are not redistributed).")
        st.write({k: str(row[k]) for k in ["article_type", "gender", "base_colour", "usage", "season", "cohort", "launch_date"]})
    with c2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=f["week"], y=f["hi"], line=dict(width=0), showlegend=False))
        fig.add_trace(go.Scatter(x=f["week"], y=f["lo"], fill="tonexty", line=dict(width=0), name="80% interval", fillcolor="rgba(0,114,178,0.2)"))
        fig.add_trace(go.Scatter(x=f["week"], y=f["pred"], name=f"forecast ({model})", line=dict(color="#0072B2")))
        fig.add_trace(go.Scatter(x=f["week"], y=f["actual"], name="actual (hold-out)", line=dict(color="black", dash="dot")))
        fig.update_layout(title="12-week forecast vs actual (simulated units)", xaxis_title="week since launch", yaxis_title="units", height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Wide intervals = high uncertainty: a cold-start forecast cannot see product-specific demand shocks. The interval comes from "
                   "validation residuals, so it can under-cover when the test collection drifts from validation.")

with tab2:
    n = nb[nb["product_id"] == pid].sort_values("rank")
    st.write("Visually most similar *historical* products (cosine similarity of image embeddings; only products whose 12-week sales were complete before launch).")
    cols = st.columns(5)
    for c, (_, r) in zip(cols, n.head(5).iterrows(), strict=False):
        im2 = image_of(int(r["neighbour_id"]), meta)
        if im2:
            c.image(im2, width=110)
        c.caption(f"sim {r['sim']:.2f}\n{r['article_type']}, {r['base_colour']}\n{r['cohort']}")
    fig = go.Figure()
    for _, r in n.iterrows():
        fig.add_trace(go.Scatter(x=list(range(1, 13)), y=r["curve"], line=dict(color="lightgrey"), showlegend=False))
    if len(n):
        fig.add_trace(go.Scatter(x=list(range(1, 13)), y=np.mean(np.stack(n["curve"].values), 0), name="neighbour mean", line=dict(color="#D55E00", width=3)))
    fig.add_trace(go.Scatter(x=f["week"], y=f["actual"], name="actual", line=dict(color="black", dash="dot")))
    fig.update_layout(title="Weekly sales of similar historical products", height=380)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    allm = fc[fc["product_id"] == pid].pivot_table(index="week", columns="model", values="pred")
    fig = go.Figure([go.Scatter(x=allm.index, y=allm[m], name=m) for m in allm.columns])
    fig.add_trace(go.Scatter(x=f["week"], y=f["actual"], name="actual", line=dict(color="black", dash="dot", width=3)))
    fig.update_layout(title="All models for this product", height=400)
    st.plotly_chart(fig, use_container_width=True)
    st.subheader("Hold-out benchmark (all test products)")
    st.dataframe(comp[["model", "wape", "cum12_wape", "mae", "rmse", "bias", "wape_improvement_vs_baseline", "interval_coverage"]].round(3), hide_index=True)

with tab4:
    ca = CostAssumptions(price, cost, salv)
    if ca.underage <= 0 or ca.overage < 0:
        st.error("Need price > cost >= clearance value.")
    else:
        resid = np.array(list(cq["quantiles"].values()))
        pt = float(f["pred"].sum())
        bq = buy_quantity(pt, resid, ca)
        samples = np.expm1(np.log1p(pt) + resid)
        a, b, c = st.columns(3)
        a.metric("Point forecast (12 wk, sim. units)", f"{pt:,.0f}")
        b.metric(f"Suggested buy (q={ca.critical_ratio:.2f})", f"{bq['quantity']:,.0f}")
        c.metric("80% demand range", f"{bq['p10']:,.0f} - {bq['p90']:,.0f}")
        qs = np.linspace(max(1, bq["p10"] * 0.5), bq["p90"] * 1.5, 60)
        fig = go.Figure(go.Scatter(x=qs, y=[expected_profit(q, samples, ca) for q in qs]))
        fig.add_vline(x=bq["quantity"], line_dash="dash")
        fig.update_layout(title="Expected profit vs order quantity (illustrative economics)", xaxis_title="order quantity", yaxis_title="expected profit", height=330)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"* **Over-forecast** by one unit costs {ca.overage:.0f} (markdown); **under-forecast** loses {ca.underage:.0f} margin. "
                    f"Under-buying is {ca.underage / max(ca.overage, 1e-9):.1f}x costlier, so the buy sits above the median forecast.\n"
                    "* Quantities are in *simulated units* and rely on illustrative cost assumptions; they illustrate the method only.")
