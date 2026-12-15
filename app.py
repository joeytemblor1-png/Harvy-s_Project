"""
Water Resources Analytics Dashboard
Descriptive & predictive analysis of the Physical Supply Table for Water Resources (2010-2025).
Run with:  streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import ml_utils as ml
from data_utils import (INDUSTRY_TOTAL, ML_REQUIRED, RAW_REQUIRED, TARGET, clean, feature_columns, info_table,
                        missing_columns, read_table)
from styles import callout, hero, inject_css, section, side_label, sidebar_brand, status

# --- edit these lines for your submission --------------------------------------------------------
PROJECT_TITLE = "Physical Supply of Water Resources"
AUTHOR = "Abalayan · Lumanog · Dahildahil"
COURSE = "Midterm Project · Data Analytics"
# -------------------------------------------------------------------------------------------------

DEFAULT_DATA = Path(__file__).parent / "data" / "water_raw.csv"
FILE_TYPES = ["csv", "xlsx", "xls", "json"]
SECTORS = ["Agriculture, Forestry and Fishing", "Mining and Quarrying, Manufacturing, and Construction",
           "Electricity, Gas, Steam, and Airconditioning Supply", "Water Supply", "Other Industries"]

st.set_page_config(page_title="Water Resources Analytics", page_icon="💧", layout="wide", initial_sidebar_state="expanded")
inject_css()


# ======================================================================================= SIDEBAR
def load_upload(uploaded, label, required):
    if uploaded is None:
        return None, None
    try:
        df = clean(read_table(uploaded))
    except Exception as exc:  # noqa: BLE001 - surface any parsing problem to the user
        return None, f"{label}: could not read file ({exc})"
    missing = missing_columns(df, required)
    if missing:
        return None, f"{label}: missing column(s) {', '.join(missing)}"
    if len(feature_columns(df)) < 2:
        return None, f"{label}: needs at least two numeric feature columns"
    return df, None


with st.sidebar:
    sidebar_brand("Dashboard", "Water resources · 2010–2025")

    side_label("Upload data")
    raw_file = st.file_uploader("Raw dataset", type=FILE_TYPES, key="raw",
                                help="Used for the descriptive analytics. The title row above the header is handled automatically.")
    ml_file = st.file_uploader("Structured dataset (machine learning)", type=FILE_TYPES, key="ml",
                               help="Optional. Used to train the predictive and supervised models. If you skip it, the cleaned raw dataset is used.")
    raw_df, raw_err = load_upload(raw_file, "Raw dataset", RAW_REQUIRED)
    ml_df, ml_err = load_upload(ml_file, "Structured dataset", ML_REQUIRED)

    if raw_df is None:
        raw_df, raw_source = clean(read_table(DEFAULT_DATA)), "Bundled sample dataset"
    else:
        raw_source = raw_file.name
    ml_source = ml_file.name if ml_df is not None else "Cleaned raw dataset"
    if ml_df is None:
        ml_df = raw_df
    status(f"<b>Raw:</b> {raw_source}", "ok" if raw_file and not raw_err else "warn")
    status(f"<b>ML:</b> {ml_source}", "ok" if ml_file and not ml_err else "warn")
    for err in (raw_err, ml_err):
        if err:
            st.error(err)
            st.caption("Using the fallback dataset instead.")

    # Class label shared by every descriptive chart (above / below the median Total Supply)
    median_supply = float(raw_df[TARGET].median())
    raw_df = raw_df.assign(Class=(raw_df[TARGET] > median_supply).map({True: "Above Median", False: "Below Median"}))

    side_label("Descriptive filters")
    hide_totals = st.toggle("Hide total / subtotal rows", value=False,
                            help="Rows such as TOTAL SUPPLY or TOTAL RETURN FLOWS add up other rows. "
                                 "The notebook keeps them, so they are shown by default.")
    years = sorted(raw_df["Year"].unique())
    with st.expander("Year and input category", expanded=False):
        yr = st.slider("Year range", int(min(years)), int(max(years)), (int(min(years)), int(max(years))))
        items = sorted(raw_df["Line item"].unique())
        sel_items = st.multiselect("Input categories", items, default=items)
    st.caption("Filters apply to the descriptive tab only. Models always use the full dataset, as in the notebook.")
    st.markdown(f'<div class="status" style="margin-top:1.4rem"><b>{AUTHOR}</b><br>{COURSE}</div>', unsafe_allow_html=True)

desc_df = raw_df[raw_df["Year"].between(*yr) & raw_df["Line item"].isin(sel_items)]
if hide_totals:
    desc_df = desc_df[desc_df["Row type"] == "Line item"]

# ========================================================================================= HEADER
hero(PROJECT_TITLE,
     "How much water enters the economy, who uses it and where it goes. Explore the physical supply table, then see how well three "
     "classifiers can tell whether a record's Total Supply sits above or below the median.",
     [f"{len(raw_df):,} records", f"{raw_df['Year'].min()}–{raw_df['Year'].max()}", f"{raw_df['Line item'].nunique()} input categories",
      "Naive Bayes · Decision Tree · Logistic Regression"])

if desc_df.empty:
    st.warning("No records match the current filters. Widen the filters in the sidebar to continue.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Records analysed", f"{len(desc_df):,}")
k2.metric("Years covered", f"{desc_df['Year'].min()}–{desc_df['Year'].max()}")
k3.metric("Input categories", desc_df["Line item"].nunique())
k4.metric("Median Total Supply", f"{median_supply:,.1f}", help="Threshold that separates the 'Above Median' and 'Below Median' classes.")

tab_desc, tab_pred, tab_sup = st.tabs(["Descriptive Analytics", "Predictive Analytics", "Supervised Models"])

# ============================================================================ DESCRIPTIVE ANALYTICS
with tab_desc:
    section("Dataset overview", "What the table contains after cleaning: symbols such as '..' are stripped, values are converted to numbers and gaps are set to 0.")
    shown = desc_df.drop(columns=["Inputs", "Row type", "Class"], errors="ignore")
    shown = shown[["Year", "Line item"] + [c for c in shown.columns if c not in ("Year", "Line item")]]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Preview (first 10 rows)**")
        st.dataframe(shown.head(10), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Structure**")
        st.dataframe(info_table(shown), hide_index=True, width="stretch")
    with st.expander("Summary statistics"):
        st.dataframe(shown.drop(columns=["Line item"], errors="ignore").describe().round(1).T, width="stretch")
    callout("<b>Data note.</b> The file has a title row above the real header, which the app skips automatically. Some rows (for example <i>TOTAL SUPPLY</i>) are "
            "subtotals of other rows. They stay in by default to match the notebook; use <i>Hide total / subtotal rows</i> in the sidebar to chart line items only.", "note")

    section("Industry use vs. total supply", "Each point is one record. Colour shows whether its Total Supply is above or below the median.")
    numeric = [c for c in desc_df.select_dtypes("number").columns if c != "Year"]
    sc1, sc2, sc3 = st.columns([1, 1, 1])
    x_col = sc1.selectbox("X axis", numeric, index=numeric.index(INDUSTRY_TOTAL) if INDUSTRY_TOTAL in numeric else 0)
    y_col = sc2.selectbox("Y axis", numeric, index=numeric.index(TARGET) if TARGET in numeric else 1)
    log_axes = sc3.checkbox("Logarithmic axes", value=False, help="Useful because a few records are far larger than the rest. Zero values are hidden.")
    st.plotly_chart(charts.scatter(desc_df, x_col, y_col, log_axes), width="stretch")
    if (x_col, y_col) == (INDUSTRY_TOTAL, TARGET):
        st.markdown('<div class="caption">Records above the median sit along the upper diagonal: the more water industry uses, the higher the total supply.</div>', unsafe_allow_html=True)

    section("Class balance and leading categories")
    top_n = st.slider("Categories to show", 3, min(15, desc_df["Line item"].nunique()), min(8, desc_df["Line item"].nunique()))
    a, b = st.columns(2)
    a.plotly_chart(charts.class_pie(desc_df), width="stretch")
    b.plotly_chart(charts.top_inputs_bar(desc_df, top_n), width="stretch")
    lead = desc_df.groupby("Line item")[TARGET].mean().sort_values(ascending=False)
    callout(f"<b>Reading the charts.</b> The median splits the full table evenly, so the target is balanced by design. "
            f"<b>{lead.index[0].title()}</b> has the highest average Total Supply ({lead.iloc[0]:,.0f}).", "info")

    section("Trends and composition", "Supporting views that show how the figures move over time and who uses the water.")
    default_items = [i for i in ["TOTAL SUPPLY", "TOTAL SUPPLY ABSTRACTED WATER", "TOTAL RETURN FLOWS"] if i in desc_df["Line item"].unique()]
    pick = st.multiselect("Categories to trace", sorted(desc_df["Line item"].unique()), default=default_items or sorted(desc_df["Line item"].unique())[:3])
    if pick:
        st.plotly_chart(charts.yearly_trend(desc_df, pick), width="stretch")
    avail_sectors = [c for c in SECTORS + ["Households"] if c in desc_df.columns]
    if avail_sectors:
        year_pick = st.select_slider("Year", options=sorted(desc_df["Year"].unique()), value=int(desc_df["Year"].max()))
        st.plotly_chart(charts.sector_stack(desc_df, year_pick, avail_sectors), width="stretch")
    corr_cols = [c for c in desc_df.select_dtypes("number").columns if c != "Year"]
    st.plotly_chart(charts.correlation(desc_df, corr_cols), width="stretch")

# ============================================================================ PREDICTIVE ANALYTICS
with tab_pred:
    try:
        fit = ml.fit_all(ml_df)
    except ValueError as exc:
        st.error(f"The models could not be trained on this data: {exc}")
        st.stop()
    res = fit["results"]

    section("Will Total Supply be above the median?",
            "The prediction task: given a record's sector and household figures, classify its Total Supply as <i>Above Median</i> (1) or <i>Below Median</i> (0).")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Median threshold", f"{fit['median']:,.1f}")
    p2.metric("Above-median share", f"{fit['positive_rate']:.0%}")
    p3.metric("Training / test records", f"{fit['n_train']} / {fit['n_test']}")
    p4.metric("Predictor columns", len(fit["features"]))

    parts = [c for c in [INDUSTRY_TOTAL, "Households", "Accumulation", "Flows from the environment"] if c in ml_df.columns]
    if len(parts) == 4:
        gap = (ml_df[parts].sum(axis=1) - ml_df[TARGET]).abs()
        callout(f"<b>Why scores are so high.</b> In <b>{(gap <= 1).mean():.0%}</b> of records, Total Supply equals {INDUSTRY_TOTAL} + Households + Accumulation + "
                "Flows from the environment (within 1 unit). Because the target is almost a sum of its own predictors, every model scores very well, and the "
                "unpruned Decision Tree can reach a perfect result. Present these numbers as a demonstration of the method rather than a forecast.", "note")

    section("ROC curves", "How well each model ranks above-median records ahead of below-median ones. The closer to the top-left corner, the better.")
    r1, r2 = st.columns([3, 2])
    r1.plotly_chart(charts.roc_comparison(res), width="stretch")
    with r2:
        st.markdown("**Area under the curve**")
        auc_tbl = fit["comparison"][["Algorithm", "AUC"]].sort_values("AUC", ascending=False)
        st.dataframe(auc_tbl.style.format({"AUC": "{:.4f}"}), hide_index=True, width="stretch")
        st.markdown('<div class="caption">An AUC of 1.0 is a perfect ranking; 0.5 is no better than a coin flip.</div>', unsafe_allow_html=True)

    st.markdown("### One-vs-rest ROC curves")
    st.markdown('<div class="section-intro">Each class is scored against the other. With only two classes the two curves mirror each other and share the same AUC.</div>', unsafe_allow_html=True)
    o1, o2, o3 = st.columns(3)
    for col, name in zip((o1, o2, o3), ml.MODELS):
        col.plotly_chart(charts.roc_ovr(name, res[name]), width="stretch")

    section("What-if scoring", "Start from a real record or a blank one, adjust the values and see how each model classifies it.")
    labels = ["Blank record"]
    if "Line item" in ml_df.columns and "Year" in ml_df.columns:
        labels += [f"{y} · {n}" for y, n in zip(ml_df["Year"], ml_df["Line item"])]
    else:
        labels += [f"Row {i}" for i in ml_df.index]
    rec_choice = st.selectbox("Starting point", labels)
    base_vals = {f: 0.0 for f in fit["features"]}
    actual_total = None
    if rec_choice != "Blank record":
        row = ml_df.iloc[labels.index(rec_choice) - 1]
        base_vals = {f: float(row[f]) for f in fit["features"]}
        actual_total = float(row[TARGET])
    values, grid = {}, st.columns(3)
    for i, f in enumerate(fit["features"]):
        values[f] = grid[i % 3].number_input(f, min_value=0.0, value=base_vals[f], step=100.0, format="%.0f", key=f"wi_{rec_choice}_{f}")
    scored = ml.score_record(fit, values)
    st.markdown("**Model verdicts**")
    v = st.columns(3)
    for col, name in zip(v, ml.MODELS):
        cls, p = scored[name]
        col.metric(name, "Above median" if cls else "Below median", f"P(above) = {p:.0%}", delta_color="off")
    if actual_total is not None:
        st.caption(f"Recorded Total Supply for this record: {actual_total:,.0f} — {'above' if actual_total > fit['median'] else 'at or below'} the median of {fit['median']:,.1f}.")

# ================================================================================ SUPERVISED MODELS
with tab_sup:
    section("Supervised learning", "Three classifiers learn the same task on a stratified 70/30 split (random state 42): "
            "Gaussian Naive Bayes, a Decision Tree and Logistic Regression on standardised features.")
    comp = fit["comparison"]
    best = comp.sort_values(["Accuracy", "F1-Score"], ascending=False).iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Algorithms compared", len(comp))
    s2.metric("Top accuracy", best["Algorithm"], f"{best['Accuracy']:.2%}", delta_color="off")
    s3.metric("Training / test records", f"{fit['n_train']} / {fit['n_test']}")
    s4.metric("Features", len(fit["features"]))

    t_nb, t_dt, t_lr, t_cmp = st.tabs(["Naive Bayes", "Decision Tree", "Logistic Regression", "Algorithm comparison"])

    def model_block(name, extra_fig=None):
        r = res[name]
        cols = st.columns(4)
        for c, (k, val) in zip(cols, r["metrics"].items()):
            c.metric(k, f"{val:.4f}")
        left, right = st.columns(2)
        left.plotly_chart(charts.confusion(r["cm"], name), width="stretch")
        if extra_fig is not None:
            right.plotly_chart(extra_fig, width="stretch")
            st.markdown("**Classification report**")
            st.dataframe(r["report"], width="stretch")
        else:
            right.markdown("**Classification report**")
            right.dataframe(r["report"], width="stretch")
            cm = r["cm"]
            right.markdown(f'<div class="caption">{cm[0, 0]} below-median and {cm[1, 1]} above-median records were classified correctly; '
                           f'{cm[0, 1]} false positives and {cm[1, 0]} false negatives.</div>', unsafe_allow_html=True)

    with t_nb:
        section("Gaussian Naive Bayes", "Assumes each feature follows a bell curve within each class and combines them with Bayes' theorem. Fast and a useful baseline.")
        model_block("Naive Bayes")
        with st.expander("Model setup"):
            st.markdown("- **Target:** Is Total Supply above its median?\n- **Features:** " + ", ".join(fit["features"]) +
                        "\n- **Settings:** GaussianNB defaults, 70/30 stratified split, random state 42")
    with t_dt:
        section("Decision Tree Classifier", "Splits the data with a sequence of yes/no questions on the features. It is left unpruned, so it can fit the training data very closely.")
        model_block("Decision Tree", charts.bar_h(fit["features"], fit["dt_importance"], charts.GREEN, "Feature importances — Decision Tree", "Relative importance"))
        with st.expander("Model setup"):
            st.markdown("- **Settings:** no depth limit, random state 42\n- **Why it can reach 100%:** a deep tree can isolate the one or two columns "
                        "that almost determine the target, and the test records follow the same pattern.")
    with t_lr:
        section("Logistic Regression", "Estimates the probability of 'Above Median' from a weighted sum of standardised features. Coefficients show direction and strength.")
        model_block("Logistic Regression", charts.bar_h(fit["features"], fit["lr_coef"], None, "Feature coefficients — Logistic Regression",
                                                         "Coefficient (log-odds impact)", signed=True))
        with st.expander("Model setup"):
            st.markdown("- **Preprocessing:** StandardScaler fitted on the training set\n- **Settings:** max 1,000 iterations, random state 42")

    with t_cmp:
        section("Algorithm performance comparison", "All three models scored on the same held-out records.")
        metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
        pct = comp[["Algorithm"] + metric_cols]
        st.dataframe(pct.style.format({c: "{:.2%}" for c in metric_cols}).highlight_max(subset=metric_cols, color="#CDEBE7"),
                     hide_index=True, width="stretch")
        st.download_button("Download comparison (CSV)", comp.round(4).to_csv(index=False).encode(), "algorithm_comparison.csv", "text/csv")
        st.plotly_chart(charts.metric_bars(comp), width="stretch")

        st.markdown("### Confusion matrices side by side")
        m1, m2, m3 = st.columns(3)
        for col, name in zip((m1, m2, m3), ml.MODELS):
            col.plotly_chart(charts.confusion(res[name]["cm"], name, name, 340), width="stretch")

        st.markdown("### Key insights")
        ranked = comp.sort_values(["Accuracy", "F1-Score"], ascending=False)
        notes = []
        for i, (_, row) in enumerate(ranked.iterrows()):
            name, prec, rec, f1 = row["Algorithm"], row["Precision"], row["Recall"], row["F1-Score"]
            if all(row[m] >= 0.9999 for m in metric_cols):
                notes.append(f"**{name}** achieved perfect performance (100% on every metric) on this split.")
            elif prec >= 0.9999 and rec < 0.9999:
                notes.append(f"**{name}** reached perfect precision (no false positives) but missed some true positives, so recall is {rec:.2%}.")
            elif rec >= 0.9999 and prec < 0.9999:
                notes.append(f"**{name}** caught every above-median record (recall 100%) but raised some false alarms, so precision is {prec:.2%}.")
            else:
                notes.append(f"**{name}** {'followed' if i else 'led'} with a balanced result: {row['Accuracy']:.2%} accuracy and {f1:.2%} F1-score.")
        st.markdown("\n".join(f"- {n}" for n in notes))
        callout("<b>Caution.</b> Total Supply is almost the sum of several predictors, so these scores reflect that arithmetic more than hidden patterns. "
                "The ranking is still useful for comparing how each algorithm copes with it.", "note")

st.markdown(f'<div class="footer">{PROJECT_TITLE} · {AUTHOR} · {COURSE}</div>', unsafe_allow_html=True)
