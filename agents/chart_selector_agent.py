# ==================================
# FILE: agents/chart_selector_agent.py
# PURPOSE: Smart Chart Selection Agent
# ENHANCED: Now recommends specific chart types based on data types.
# ==================================

import pandas as pd

class ChartSelectorAgent:

    @staticmethod
    def analyze_columns(df):
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

        return {
            "numeric": numeric_cols,
            "categorical": categorical_cols,
            "date": date_cols
        }

    @staticmethod
    def recommend_charts(df):
        """Recommends specific chart configurations based on column types."""
        cols_info = ChartSelectorAgent.analyze_columns(df)
        num_cols = cols_info["numeric"]
        cat_cols = cols_info["categorical"]
        date_cols = cols_info["date"]

        recommendations = []

        if len(cat_cols) >= 1 and len(num_cols) >= 1:
            recommendations.append({
                "type": "bar",
                "title": f"Bar Chart: {num_cols[0]} by {cat_cols[0]}",
                "x": cat_cols[0],
                "y": num_cols[0]
            })

        if len(num_cols) >= 2:
            recommendations.append({
                "type": "scatter",
                "title": f"Scatter Plot: {num_cols[0]} vs {num_cols[1]}",
                "x": num_cols[0],
                "y": num_cols[1]
            })

        if len(date_cols) >= 1 and len(num_cols) >= 1:
            recommendations.append({
                "type": "line",
                "title": f"Time Series: {num_cols[0]} over Time",
                "x": date_cols[0],
                "y": num_cols[0]
            })

        if len(cat_cols) >= 1:
            # Check unique values to not explode pie chart
            if df[cat_cols[0]].nunique() <= 10:
                recommendations.append({
                    "type": "pie",
                    "title": f"Distribution of {cat_cols[0]}",
                    "x": cat_cols[0],
                    "y": None
                })
        
        if len(num_cols) >= 1:
            recommendations.append({
                "type": "histogram",
                "title": f"Distribution of {num_cols[0]}",
                "x": num_cols[0],
                "y": None
            })

        return recommendations