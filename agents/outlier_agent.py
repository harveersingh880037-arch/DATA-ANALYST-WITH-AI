"""
FILE: agents/outlier_agent.py
PURPOSE: Outlier Detection Agent using IQR method
"""

import pandas as pd
import plotly.express as px


class OutlierAgent:

    @staticmethod
    def detect_outliers(df):
        """
        Detects outliers in all numeric columns using IQR method.
        Returns a dict: {column_name: outlier_count}
        BUG FIX: 'return results' was inside the loop — moved outside.
        """
        numeric_cols = df.select_dtypes(include=["number"]).columns
        results = {}

        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - (1.5 * iqr)
            upper = q3 + (1.5 * iqr)

            outlier_mask = (df[col] < lower) | (df[col] > upper)
            results[col] = int(outlier_mask.sum())

        return results  # ✅ Fixed: was inside the loop before

    @staticmethod
    def get_outlier_bounds(df):
        """Returns lower/upper bounds per numeric column."""
        numeric_cols = df.select_dtypes(include=["number"]).columns
        bounds = {}

        for col in numeric_cols:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            bounds[col] = {
                "lower": round(q1 - 1.5 * iqr, 4),
                "upper": round(q3 + 1.5 * iqr, 4),
                "q1": round(q1, 4),
                "q3": round(q3, 4),
            }

        return bounds

    @staticmethod
    def outlier_boxplot(df, col):
        """Returns a Plotly box plot for a specific column highlighting outliers."""
        fig = px.box(
            df,
            y=col,
            title=f"📦 Box Plot — {col} (Outliers Highlighted)",
            template="plotly_dark",
            points="outliers",
            color_discrete_sequence=["#7C3AED"],
        )
        fig.update_layout(height=400)
        return fig