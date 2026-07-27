"""
FILE: agents/correlation_agent.py
PURPOSE: Correlation Analysis Agent
"""

import pandas as pd
import plotly.express as px


class CorrelationAgent:

    @staticmethod
    def get_correlation(df):
        """Returns raw correlation matrix DataFrame."""
        numeric_df = df.select_dtypes(include=["int64", "float64", "number"])

        if numeric_df.shape[1] < 2:
            return None

        return numeric_df.corr()

    @staticmethod
    def generate_correlation(df):
        """
        Returns correlation matrix DataFrame.
        Called by app.py on the Correlation page.
        """
        numeric_df = df.select_dtypes(include=["number"])

        if numeric_df.shape[1] < 2:
            return pd.DataFrame({"Info": ["Not enough numeric columns for correlation."]})

        return numeric_df.corr().round(3)

    @staticmethod
    def correlation_heatmap(df):
        """Returns a Plotly heatmap figure of the correlation matrix."""
        numeric_df = df.select_dtypes(include=["number"])

        if numeric_df.shape[1] < 2:
            return None

        corr = numeric_df.corr().round(3)

        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            title="🔗 Correlation Heatmap",
            aspect="auto",
            template="plotly_dark",
        )
        fig.update_layout(height=500)
        return fig
