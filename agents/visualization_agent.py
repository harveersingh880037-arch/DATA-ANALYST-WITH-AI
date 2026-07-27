"""
FILE: agents/visualization_agent.py
PURPOSE: Smart Visualization Engine
BUG FIX: Box plots, scatter, heatmap, bar, pie were all nested inside
         histogram loop — fixed by keeping all chart groups at top level.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


class VisualizationAgent:

    @staticmethod
    def create_charts(df):
        """
        Creates a rich set of charts based on column types.
        Returns a list of Plotly figures.
        """
        charts = []

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        # --------------------------------------------------
        # 1. HISTOGRAMS (up to 5 numeric columns)
        # --------------------------------------------------
        for col in numeric_cols[:5]:
            fig = px.histogram(
                df,
                x=col,
                nbins=30,
                title=f"📊 Distribution — {col}",
                template="plotly_dark",
                color_discrete_sequence=["#7C3AED"],
                marginal="box",
            )
            fig.update_layout(height=400)
            charts.append(fig)

        # --------------------------------------------------
        # 2. BOX PLOTS (up to 5 numeric columns)
        # --------------------------------------------------
        for col in numeric_cols[:5]:
            fig = px.box(
                df,
                y=col,
                title=f"📦 Box Plot — {col}",
                template="plotly_dark",
                points="outliers",
                color_discrete_sequence=["#10B981"],
            )
            fig.update_layout(height=400)
            charts.append(fig)

        # --------------------------------------------------
        # 3. VIOLIN PLOTS (up to 3 numeric columns)
        # --------------------------------------------------
        for col in numeric_cols[:3]:
            fig = px.violin(
                df,
                y=col,
                box=True,
                points="all",
                title=f"🎻 Violin Plot — {col}",
                template="plotly_dark",
                color_discrete_sequence=["#F59E0B"],
            )
            fig.update_layout(height=400)
            charts.append(fig)

        # --------------------------------------------------
        # 4. SCATTER PLOT (first two numeric columns)
        # --------------------------------------------------
        if len(numeric_cols) >= 2:
            color_col = categorical_cols[0] if categorical_cols else None
            fig = px.scatter(
                df,
                x=numeric_cols[0],
                y=numeric_cols[1],
                color=color_col,
                title=f"🔵 Scatter — {numeric_cols[0]} vs {numeric_cols[1]}",
                template="plotly_dark",
                trendline="ols" if len(df) < 10000 else None,
                opacity=0.7,
            )
            fig.update_layout(height=450)
            charts.append(fig)

        # --------------------------------------------------
        # 5. CORRELATION HEATMAP
        # --------------------------------------------------
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr().round(3)
            fig = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                title="🔗 Correlation Heatmap",
                template="plotly_dark",
                aspect="auto",
            )
            fig.update_layout(height=500)
            charts.append(fig)

        # --------------------------------------------------
        # 6. BAR CHART (categorical vs numeric)
        # --------------------------------------------------
        if categorical_cols and numeric_cols:
            cat_col = categorical_cols[0]
            num_col = numeric_cols[0]
            top_cats = df[cat_col].value_counts().head(15).index
            bar_df = df[df[cat_col].isin(top_cats)]
            fig = px.bar(
                bar_df.groupby(cat_col)[num_col].mean().reset_index(),
                x=cat_col,
                y=num_col,
                title=f"📊 Avg {num_col} by {cat_col}",
                template="plotly_dark",
                color=num_col,
                color_continuous_scale="Viridis",
            )
            fig.update_layout(height=450)
            charts.append(fig)

        # --------------------------------------------------
        # 7. PIE CHART (categorical column distribution)
        # --------------------------------------------------
        if categorical_cols:
            cat_col = categorical_cols[0]
            counts = df[cat_col].value_counts().head(10)
            fig = px.pie(
                names=counts.index,
                values=counts.values,
                title=f"🥧 Distribution — {cat_col}",
                template="plotly_dark",
                hole=0.3,
            )
            fig.update_layout(height=450)
            charts.append(fig)

        # --------------------------------------------------
        # 8. LINE CHART (if date-like column exists)
        # --------------------------------------------------
        date_cols = [
            col for col in df.columns
            if "date" in col.lower() or "time" in col.lower() or "year" in col.lower() or "month" in col.lower()
        ]
        if date_cols and numeric_cols:
            try:
                date_col = date_cols[0]
                num_col = numeric_cols[0]
                line_df = df[[date_col, num_col]].dropna().copy()
                line_df[date_col] = pd.to_datetime(line_df[date_col], errors="coerce")
                line_df = line_df.dropna().sort_values(date_col)
                if len(line_df) > 1:
                    fig = px.line(
                        line_df,
                        x=date_col,
                        y=num_col,
                        title=f"📈 Time Series — {num_col} over {date_col}",
                        template="plotly_dark",
                        color_discrete_sequence=["#3B82F6"],
                    )
                    fig.update_layout(height=420)
                    charts.append(fig)
            except Exception:
                pass

        # --------------------------------------------------
        # 9. COUNT PLOT for all categorical columns
        # --------------------------------------------------
        for cat_col in categorical_cols[:3]:
            counts = df[cat_col].value_counts().head(15).reset_index()
            counts.columns = [cat_col, "Count"]
            fig = px.bar(
                counts,
                x=cat_col,
                y="Count",
                title=f"📊 Value Counts — {cat_col}",
                template="plotly_dark",
                color="Count",
                color_continuous_scale="Teal",
            )
            fig.update_layout(height=400)
            charts.append(fig)

        # --------------------------------------------------
        # 10. PAIR SCATTER (first 3 numeric if available)
        # --------------------------------------------------
        if len(numeric_cols) >= 3:
            try:
                color_col = categorical_cols[0] if categorical_cols else None
                fig = px.scatter_matrix(
                    df,
                    dimensions=numeric_cols[:4],
                    color=color_col,
                    title="🔀 Scatter Matrix",
                    template="plotly_dark",
                    opacity=0.5,
                )
                fig.update_layout(height=600)
                charts.append(fig)
            except Exception:
                pass

        return charts