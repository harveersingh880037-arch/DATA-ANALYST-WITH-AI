"""
FILE: utils/chart_generator.py
PURPOSE: Reusable Chart Generation Utility Functions
         Previously empty file — now fully implemented.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


TEMPLATE = "plotly_dark"
COLOR_PRIMARY = "#7C3AED"
COLOR_SUCCESS = "#10B981"
COLOR_WARNING = "#F59E0B"
COLOR_DANGER  = "#EF4444"
COLOR_INFO    = "#3B82F6"


def make_histogram(df: pd.DataFrame, col: str, bins: int = 30) -> go.Figure:
    """Histogram with marginal box for a numeric column."""
    fig = px.histogram(
        df, x=col, nbins=bins,
        title=f"📊 Distribution — {col}",
        template=TEMPLATE,
        color_discrete_sequence=[COLOR_PRIMARY],
        marginal="box",
    )
    fig.update_layout(height=420)
    return fig


def make_box(df: pd.DataFrame, col: str, color_col: str = None) -> go.Figure:
    """Box plot with outlier points."""
    fig = px.box(
        df, y=col, color=color_col,
        title=f"📦 Box Plot — {col}",
        template=TEMPLATE,
        points="outliers",
        color_discrete_sequence=[COLOR_SUCCESS],
    )
    fig.update_layout(height=420)
    return fig


def make_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str = None,
    trendline: bool = True,
) -> go.Figure:
    """Scatter plot with optional trendline and color grouping."""
    fig = px.scatter(
        df, x=x_col, y=y_col, color=color_col,
        title=f"🔵 {x_col} vs {y_col}",
        template=TEMPLATE,
        trendline="ols" if trendline and len(df) < 10000 else None,
        opacity=0.7,
    )
    fig.update_layout(height=450)
    return fig


def make_line(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str = None,
) -> go.Figure:
    """Line chart — typically for time series data."""
    fig = px.line(
        df, x=x_col, y=y_col, color=color_col,
        title=f"📈 {y_col} over {x_col}",
        template=TEMPLATE,
        color_discrete_sequence=[COLOR_INFO],
    )
    fig.update_layout(height=430)
    return fig


def make_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    top_n: int = 15,
) -> go.Figure:
    """Grouped/aggregated bar chart."""
    bar_df = df.groupby(x_col)[y_col].mean().nlargest(top_n).reset_index()
    fig = px.bar(
        bar_df, x=x_col, y=y_col,
        title=f"📊 Avg {y_col} by {x_col} (Top {top_n})",
        template=TEMPLATE,
        color=y_col,
        color_continuous_scale="Viridis",
    )
    fig.update_layout(height=450)
    return fig


def make_pie(df: pd.DataFrame, col: str, top_n: int = 10) -> go.Figure:
    """Donut pie chart of top N category values."""
    counts = df[col].value_counts().head(top_n)
    fig = px.pie(
        names=counts.index, values=counts.values,
        title=f"🥧 {col} Distribution",
        template=TEMPLATE,
        hole=0.35,
    )
    fig.update_layout(height=450)
    return fig


def make_heatmap(df: pd.DataFrame) -> go.Figure:
    """Correlation heatmap for all numeric columns."""
    numeric_df = df.select_dtypes(include=["number"])
    corr = numeric_df.corr().round(3)
    fig = px.imshow(
        corr, text_auto=True,
        color_continuous_scale="RdBu_r",
        title="🔗 Correlation Heatmap",
        template=TEMPLATE,
        aspect="auto",
    )
    fig.update_layout(height=520)
    return fig


def make_violin(df: pd.DataFrame, col: str, group_col: str = None) -> go.Figure:
    """Violin plot with optional grouping."""
    fig = px.violin(
        df, y=col, color=group_col,
        box=True, points="all",
        title=f"🎻 Violin Plot — {col}",
        template=TEMPLATE,
        color_discrete_sequence=[COLOR_WARNING],
    )
    fig.update_layout(height=430)
    return fig


def make_forecast_chart(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    date_col: str,
    value_col: str,
) -> go.Figure:
    """
    Line chart combining historical data + forecast with confidence band.
    historical_df: DataFrame with date_col and value_col
    forecast_df:   DataFrame with date_col, 'Forecast', 'Lower', 'Upper'
    """
    fig = go.Figure()

    # Historical line
    fig.add_trace(go.Scatter(
        x=historical_df[date_col],
        y=historical_df[value_col],
        mode="lines",
        name="Historical",
        line=dict(color=COLOR_INFO, width=2),
    ))

    # Confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([forecast_df[date_col], forecast_df[date_col][::-1]]),
        y=pd.concat([forecast_df["Upper"], forecast_df["Lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(124,58,237,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Confidence Band",
        showlegend=True,
    ))

    # Forecast line
    fig.add_trace(go.Scatter(
        x=forecast_df[date_col],
        y=forecast_df["Forecast"],
        mode="lines+markers",
        name="Forecast",
        line=dict(color=COLOR_WARNING, width=2, dash="dash"),
        marker=dict(size=6),
    ))

    fig.update_layout(
        title=f"📈 Forecast — {value_col}",
        template=TEMPLATE,
        height=500,
        xaxis_title=date_col,
        yaxis_title=value_col,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def make_gauge(value: float, title: str = "Score", max_val: float = 100) -> go.Figure:
    """Gauge chart — useful for quality score."""
    color = (
        "#10B981" if value >= 90
        else "#F59E0B" if value >= 70
        else "#EF4444"
    )
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title, "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, max_val]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 70], "color": "rgba(239,68,68,0.2)"},
                {"range": [70, 90], "color": "rgba(245,158,11,0.2)"},
                {"range": [90, 100], "color": "rgba(16,185,129,0.2)"},
            ],
        },
    ))
    fig.update_layout(height=280, template=TEMPLATE, margin=dict(t=60, b=20))
    return fig
