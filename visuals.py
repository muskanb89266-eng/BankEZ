"""Interactive Plotly visualizations with consistent BankShield styling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NAVY = "#0B2545"
BLUE = "#0B4F8A"
SKY = "#0284C7"
TEAL = "#0D9488"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SLATE = "#64748B"

MODEL_COLOR_MAP = {
    "Logistic Regression": BLUE,
    "Decision Tree": TEAL,
    "Random Forest": SKY,
}

BASE_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, sans-serif", color="#0F172A", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    margin=dict(l=50, r=25, t=55, b=45),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def _apply_base(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(**BASE_LAYOUT, title=dict(text=title, font=dict(size=15, color=NAVY)), height=height)
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def plot_missing_values(missing_df: pd.DataFrame) -> go.Figure:
    """Plot missing value percentage by column."""
    df_plot = missing_df[missing_df["missing_count"] > 0].sort_values("missing_pct", ascending=True)
    if df_plot.empty:
        fig = go.Figure()
        fig.add_annotation(text="No missing values detected in any column.", showarrow=False, font=dict(size=14, color=TEAL))
        return _apply_base(fig, "Missing Value Profile", height=260)

    fig = px.bar(
        df_plot,
        x="missing_pct",
        y="column",
        orientation="h",
        text=df_plot["missing_pct"].map(lambda v: f"{v:.1f}%"),
        color_discrete_sequence=[BLUE],
        hover_data={"missing_count": True, "missing_pct": ":.2f"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Missing Percentage (%)", yaxis_title="Column")
    return _apply_base(fig, "Missing Value Percentage by Column", height=max(280, 32 * len(df_plot) + 110))


def plot_target_distribution(counts_df: pd.DataFrame, target_label: str) -> go.Figure:
    """Plot class balance bar chart for a target variable."""
    fig = px.bar(
        counts_df,
        x="class_label",
        y="count",
        text="label_text",
        color="class_label",
        color_discrete_sequence=[BLUE, TEAL],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="Class", yaxis_title="Observation Count")
    return _apply_base(fig, f"{target_label} Class Distribution", height=320)


def plot_confusion_matrix(tn: int, fp: int, fn: int, tp: int, model_name: str) -> go.Figure:
    """Plot annotated 2x2 confusion matrix clearly showing TP, TN, FP, FN."""
    z = [[tn, fp], [fn, tp]]
    total = max(tn + fp + fn + tp, 1)
    annotations = [
        [
            f"<b>True Negative (TN)</b><br>{tn:,} ({tn / total:.1%})",
            f"<b>False Positive (FP)</b><br>{fp:,} ({fp / total:.1%})",
        ],
        [
            f"<b>False Negative (FN)</b><br>{fn:,} ({fn / total:.1%})",
            f"<b>True Positive (TP)</b><br>{tp:,} ({tp / total:.1%})",
        ],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Negative (0)", "Predicted Positive (1)"],
            y=["Actual Negative (0)", "Actual Positive (1)"],
            colorscale=[[0.0, "#F1F5F9"], [0.5, "#7DD3FC"], [1.0, "#0B4F8A"]],
            showscale=True,
            hovertemplate="%{y} | %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    for row_idx in range(2):
        for col_idx in range(2):
            val = z[row_idx][col_idx]
            max_z = max(tn, fp, fn, tp, 1)
            font_color = "#FFFFFF" if val > 0.55 * max_z else "#0F172A"
            fig.add_annotation(
                x=["Predicted Negative (0)", "Predicted Positive (1)"][col_idx],
                y=["Actual Negative (0)", "Actual Positive (1)"][row_idx],
                text=annotations[row_idx][col_idx],
                showarrow=False,
                font=dict(color=font_color, size=12),
            )

    fig.update_yaxes(autorange="reversed")
    fig.update_layout(xaxis_title="Predicted Class", yaxis_title="Actual Class")
    return _apply_base(fig, f"Confusion Matrix — {model_name}", height=360)


def plot_roc_curves(models_dict: dict[str, dict]) -> go.Figure:
    """Plot ROC curves for all trained models."""
    fig = go.Figure()
    for m_name, res in models_dict.items():
        roc = res["roc_curve"]
        auc_val = res["metrics"]["ROC-AUC"]
        color = MODEL_COLOR_MAP.get(m_name, BLUE)
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{m_name} (ROC-AUC = {auc_val:.3f})",
                line=dict(color=color, width=2.5),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.500)",
            line=dict(color=SLATE, width=1.5, dash="dash"),
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate (1 - Specificity)", yaxis_title="True Positive Rate (Recall)")
    return _apply_base(fig, "ROC Curves Across Trained Models", height=390)


def plot_pr_curves(models_dict: dict[str, dict], prevalence: float) -> go.Figure:
    """Plot Precision-Recall curves for all trained models."""
    fig = go.Figure()
    for m_name, res in models_dict.items():
        pr = res["pr_curve"]
        pr_auc = res["metrics"]["PR-AUC"]
        color = MODEL_COLOR_MAP.get(m_name, TEAL)
        fig.add_trace(
            go.Scatter(
                x=pr["recall"],
                y=pr["precision"],
                mode="lines",
                name=f"{m_name} (PR-AUC = {pr_auc:.3f})",
                line=dict(color=color, width=2.5),
            )
        )
    fig.add_hline(
        y=prevalence,
        line_dash="dash",
        line_color=SLATE,
        annotation_text=f"Baseline Prevalence ({prevalence:.1%})",
        annotation_position="bottom right",
    )
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.05])
    return _apply_base(fig, "Precision-Recall Curves Across Trained Models", height=390)


def plot_probability_distribution(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
    threshold: float = 0.5,
) -> go.Figure:
    """Plot predicted positive-class probability histogram split by actual class."""
    df_plot = pd.DataFrame(
        {
            "Predicted Probability": y_prob,
            "Actual Outcome": np.where(y_true == 1, "Positive Class (1)", "Negative Class (0)"),
        }
    )
    fig = px.histogram(
        df_plot,
        x="Predicted Probability",
        color="Actual Outcome",
        nbins=25,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map={"Negative Class (0)": BLUE, "Positive Class (1)": CRIMSON},
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=NAVY,
        annotation_text=f"Threshold = {threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(xaxis_title="Predicted Positive Probability", yaxis_title="Record Count")
    return _apply_base(fig, f"Predicted Probability Distribution — {model_name}", height=360)


def plot_feature_importance(
    imp_df: pd.DataFrame,
    title: str,
    feature_col: str = "source_feature",
    value_col: str = "importance",
    top_n: int = 15,
    use_signed_colors: bool = False,
) -> go.Figure:
    """Plot top feature importances or signed Logistic Regression coefficients."""
    if imp_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No feature importance values available.", showarrow=False)
        return _apply_base(fig, title, height=300)

    df_top = imp_df.head(top_n).copy()
    df_top = df_top.iloc[::-1]

    if use_signed_colors:
        colors = [CRIMSON if v >= 0 else TEAL for v in df_top[value_col]]
        fig = go.Figure(
            go.Bar(
                x=df_top[value_col],
                y=df_top[feature_col],
                orientation="h",
                marker_color=colors,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Coefficient Value (Log-Odds Association)", yaxis_title="Feature")
    else:
        fig = go.Figure(
            go.Bar(
                x=df_top[value_col],
                y=df_top[feature_col],
                orientation="h",
                marker_color=BLUE,
                hovertemplate="%{y}: %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Importance / Magnitude", yaxis_title="Feature")

    return _apply_base(fig, title, height=max(320, 26 * len(df_top) + 110))


def plot_model_comparison(metrics_df: pd.DataFrame, selected_metrics: list[str]) -> go.Figure:
    """Plot grouped bar chart comparing trained models across selected metrics."""
    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=selected_metrics,
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text=melted["Score"].map(lambda v: f"{v:.3f}"),
        color_discrete_map=MODEL_COLOR_MAP,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Evaluation Metric", yaxis_title="Score", yaxis_range=[0, 1.12])
    return _apply_base(fig, "Model Performance Comparison", height=400)


def plot_anomaly_score_distribution(results_df: pd.DataFrame) -> go.Figure:
    """Plot distribution of Isolation Forest anomaly scores."""
    fig = px.histogram(
        results_df,
        x="anomaly_score",
        color="screening_status",
        nbins=30,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={"Normal Pattern": BLUE, "Unusual / Needs Review": AMBER},
    )
    fig.update_layout(
        xaxis_title="Unsupervised Anomaly Score (Higher = More Unusual)",
        yaxis_title="Observation Count",
    )
    return _apply_base(fig, "Isolation Forest Anomaly Score Distribution", height=360)


def plot_threshold_metrics(curve_df: pd.DataFrame, current_threshold: float) -> go.Figure:
    """Plot Precision, Recall, and F1 Score across classification probability thresholds."""
    fig = go.Figure()
    for metric, color in (("Precision", BLUE), ("Recall", TEAL), ("F1 Score", SKY)):
        fig.add_trace(
            go.Scatter(
                x=curve_df["threshold"],
                y=curve_df[metric],
                mode="lines+markers",
                name=metric,
                line=dict(color=color, width=2.5),
                marker=dict(size=4),
            )
        )
    fig.add_vline(
        x=current_threshold,
        line_dash="dash",
        line_color=CRIMSON,
        annotation_text=f"Selected Threshold = {current_threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis_title="Classification Probability Threshold",
        yaxis_title="Metric Score",
        yaxis_range=[0, 1.05],
    )
    return _apply_base(fig, "Precision–Recall–F1 Trade-off by Probability Threshold", height=390)
