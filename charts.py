"""Every visualization from the Colab notebook, rebuilt in Plotly, plus a few supporting views."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_utils import TARGET, shorten
from styles import BLUE, GREEN, INK, LINE, MUTED, ORANGE, PRIMARY, SAND, CORAL

CLASS_COLORS = {"Below Median": SAND, "Above Median": PRIMARY}
MODEL_COLORS = {"Naive Bayes": BLUE, "Decision Tree": GREEN, "Logistic Regression": ORANGE}
CM_SCALES = {"Naive Bayes": BLUE, "Decision Tree": GREEN, "Logistic Regression": ORANGE}
FONT = "Public Sans, sans-serif"


def _style(fig, title=None, height=420, legend=True):
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16, color=INK, family="Literata, serif")) if title else None,
        font=dict(family=FONT, color=INK, size=13), height=height, paper_bgcolor="white", plot_bgcolor="white",
        showlegend=legend, margin=dict(l=20, r=20, t=60 if title else 20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None), hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zeroline=False, linecolor=LINE)
    return fig


# --------------------------------------------------------------------------- descriptive
def scatter(df, x, y, log=False):
    d = df.copy()
    if log:
        d = d[(d[x] > 0) & (d[y] > 0)]
    fig = px.scatter(d, x=x, y=y, color="Class", symbol="Class", color_discrete_map=CLASS_COLORS, opacity=0.85,
                     hover_data={"Line item": True, "Year": True, "Class": False})
    fig.update_traces(marker=dict(size=10, line=dict(width=0.7, color="white")))
    if log:
        fig.update_xaxes(type="log"); fig.update_yaxes(type="log")
    return _style(fig, f"{x} vs. {y}", 460)


def class_pie(df):
    counts = df["Class"].value_counts().reindex(["Below Median", "Above Median"]).fillna(0)
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.45, pull=[0.05, 0], sort=False, direction="clockwise",
                           marker=dict(colors=[CLASS_COLORS[i] for i in counts.index], line=dict(color="white", width=2)),
                           textinfo="percent+value", textfont=dict(size=14), rotation=140))
    return _style(fig, "Distribution of water supply classes", 410)


def top_inputs_bar(df, top=8):
    g = df.groupby("Line item")[TARGET].mean().sort_values(ascending=False).head(top).reset_index()
    g["Label"] = g["Line item"].map(shorten)
    fig = px.bar(g.iloc[::-1], x=TARGET, y="Label", orientation="h", color=TARGET, color_continuous_scale=["#BFE3E0", PRIMARY, "#0B3C49"],
                 hover_data={"Line item": True, "Label": False}, text=g.iloc[::-1][TARGET].map("{:,.0f}".format))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(title="Average Total Supply", range=[0, float(g[TARGET].max()) * 1.2]); fig.update_yaxes(title=None)
    return _style(fig, f"Average Total Supply by input category (top {top})", 410, legend=False)


def yearly_trend(df, items):
    d = df[df["Line item"].isin(items)]
    fig = px.line(d, x="Year", y=TARGET, color="Line item", markers=True,
                  color_discrete_sequence=[PRIMARY, BLUE, SAND, GREEN, ORANGE, CORAL, "#8E7CC3", "#5B6D78"])
    fig.update_traces(line=dict(width=2.6))
    fig.update_xaxes(dtick=1)
    return _style(fig, "Total Supply over time", 430)


def sector_stack(df, year, sector_cols, top=8):
    d = df[df["Year"] == year]
    order = d.sort_values(TARGET, ascending=False).head(top)["Line item"].tolist()
    d = d[d["Line item"].isin(order)].melt(id_vars="Line item", value_vars=sector_cols, var_name="Sector", value_name="Value")
    d["Label"] = d["Line item"].map(shorten)
    fig = px.bar(d, y="Label", x="Value", color="Sector", orientation="h",
                 category_orders={"Label": [shorten(o) for o in order][::-1]},
                 color_discrete_sequence=[PRIMARY, BLUE, SAND, GREEN, ORANGE, CORAL, "#8E7CC3", "#5B6D78"])
    fig.update_yaxes(title=None); fig.update_xaxes(title="Supply by user")
    return _style(fig, f"Who uses the water — {year}, largest {top} line items", 460)


def correlation(df, cols):
    corr = df[cols].corr().round(2)
    fig = px.imshow(corr, text_auto=True, aspect="auto", zmin=-1, zmax=1,
                    color_continuous_scale=[[0, "#F3D9D4"], [0.5, "#FFFFFF"], [1, PRIMARY]])
    fig.update_layout(coloraxis_showscale=False)
    fig.update_xaxes(tickangle=-35, tickfont=dict(size=10)); fig.update_yaxes(tickfont=dict(size=10))
    fig.update_xaxes(ticktext=[shorten(c, 18) for c in corr.columns], tickvals=list(range(len(corr.columns))))
    fig.update_yaxes(ticktext=[shorten(c, 18) for c in corr.columns], tickvals=list(range(len(corr.columns))))
    return _style(fig, "Correlation between numeric columns", 520, legend=False)


# ----------------------------------------------------------------------------- models
def confusion(cm, model, title=None, height=360):
    labels = ["Below Median", "Above Median"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto="d", aspect="auto", color_continuous_scale=[[0, "#FFFFFF"], [1, CM_SCALES[model]]])
    fig.update_traces(textfont=dict(size=24))
    fig.update_xaxes(title="Predicted label", side="bottom"); fig.update_yaxes(title="True label")
    fig.update_layout(coloraxis_showscale=False)
    return _style(fig, title or f"{model} confusion matrix", height, legend=False)


def roc_comparison(results):
    fig = go.Figure()
    for name, r in results.items():
        fpr, tpr, a = r["roc"]
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC = {a:.4f})", line=dict(color=MODEL_COLORS[name], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=MUTED, dash="dash", width=1.5)))
    fig.update_xaxes(title="False positive rate", range=[0, 1]); fig.update_yaxes(title="True positive rate", range=[0, 1.05])
    _style(fig, "Receiver operating characteristic (ROC) comparison", 500)
    fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.04, xanchor="right", x=0.98, bgcolor="rgba(255,255,255,.88)", bordercolor=LINE, borderwidth=1))
    return fig


def roc_ovr(name, r):
    base = MODEL_COLORS[name]
    fig = go.Figure()
    for lab, key, color, dash in (("Below Median (class 0)", "roc0", SAND, "solid"), ("Above Median (class 1)", "roc", base, "solid")):
        fpr, tpr, a = r[key]
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{lab}  AUC {a:.4f}", line=dict(color=color, width=3, dash=dash)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False, line=dict(color=MUTED, dash="dash", width=1.5)))
    fig.update_xaxes(title="False positive rate", range=[0, 1]); fig.update_yaxes(title="True positive rate", range=[0, 1.05])
    _style(fig, f"One-vs-rest ROC — {name}", 430)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, font=dict(size=11)), margin=dict(l=20, r=20, t=60, b=20))
    return fig


def metric_bars(comp):
    m = comp.melt(id_vars="Algorithm", value_vars=["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")
    fig = px.bar(m, x="Metric", y="Score", color="Algorithm", barmode="group", color_discrete_map=MODEL_COLORS, text=m["Score"].map("{:.1%}".format))
    fig.update_traces(textposition="outside", cliponaxis=False, textfont=dict(size=11))
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%")
    return _style(fig, "Performance by algorithm", 430)


def bar_h(names, values, color, title, xlabel, signed=False):
    names, values = np.array([shorten(n, 26) for n in names]), np.array(values, dtype=float)
    order = np.argsort(values)
    colors = [PRIMARY if v >= 0 else CORAL for v in values[order]] if signed else color
    fig = go.Figure(go.Bar(x=values[order], y=names[order], orientation="h", marker_color=colors,
                           text=[f"{v:+.2f}" if signed else f"{v:.3f}" for v in values[order]], textposition="outside", cliponaxis=False))
    span = float(np.max(np.abs(values))) * 1.25 or 1
    fig.update_xaxes(title=xlabel, range=[-span, span] if signed else [0, span])
    if signed:
        fig.add_vline(x=0, line_dash="dash", line_color=INK)
    return _style(fig, title, 400, legend=False)
