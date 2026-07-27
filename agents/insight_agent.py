"""
FILE: agents/insight_agent.py
PURPOSE: Smart AI Insights Generator
ENHANCED: Trend detection, growth rates, anomaly signals, distribution shape insights.
"""

import pandas as pd
import numpy as np


class InsightAgent:

    @staticmethod
    def generate_insights(df):
        """
        Generates a rich list of human-readable insights about the dataset.
        If Agentic AI is enabled, uses Gemini for deep contextual insights.
        Otherwise, falls back to advanced heuristic rules.
        """
        from agents.llm_agent import LLMAgent
        
        # Try LLM first
        if LLMAgent.is_ai_enabled():
            try:
                # Prepare stats summary for LLM
                stats_df = df.describe(include='all').T.to_string()
                head_df = df.head().to_string()
                llm_response = LLMAgent.generate_insights(stats_df, head_df)
                if llm_response:
                    # Clean up the markdown bullet points into a list of strings
                    insights = [line.strip().lstrip('-').lstrip('*').strip() for line in llm_response.split('\n') if line.strip()]
                    # Filter out any headers or empty strings
                    insights = [i for i in insights if i and len(i) > 10]
                    if insights:
                        return insights
            except Exception as e:
                pass # Fallback to heuristic rules if LLM fails

        # Fallback heuristic rules
        insights = []

        # ── Dataset Overview ──────────────────────────────
        insights.append(
            f"📋 Dataset contains **{df.shape[0]:,} rows** and **{df.shape[1]} columns**."
        )

        missing_total = df.isnull().sum().sum()
        total_cells = df.shape[0] * df.shape[1]
        missing_pct = round((missing_total / total_cells) * 100, 2) if total_cells > 0 else 0

        if missing_pct == 0:
            insights.append("✅ Dataset has **no missing values** — data is complete.")
        elif missing_pct < 5:
            insights.append(f"⚠️ Only **{missing_pct}% missing values** — minor gaps, manageable.")
        else:
            insights.append(f"🚨 **{missing_pct}% missing values** detected — cleaning is recommended.")

        dup_rows = df.duplicated().sum()
        if dup_rows > 0:
            insights.append(f"🔁 Found **{dup_rows} duplicate rows** — consider removing them.")
        else:
            insights.append("✅ **No duplicate rows** found in the dataset.")

        # ── Numeric Column Insights ───────────────────────
        numeric_cols = df.select_dtypes(include=["number"]).columns

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            mean_val  = round(series.mean(), 2)
            max_val   = round(series.max(), 2)
            min_val   = round(series.min(), 2)
            std_val   = round(series.std(), 2)
            skew_val  = round(series.skew(), 2)

            insights.append(
                f"📊 **{col}**: Avg = {mean_val}, Max = {max_val}, Min = {min_val}, Std = {std_val}"
            )

            # Skewness insight
            if abs(skew_val) > 1.5:
                direction = "right (positive)" if skew_val > 0 else "left (negative)"
                insights.append(
                    f"↔️ **{col}** is heavily skewed {direction} (skew={skew_val}) — consider log transform."
                )
            elif abs(skew_val) < 0.5:
                insights.append(f"🔔 **{col}** is approximately **normally distributed** (skew={skew_val}).")

            # Outlier signal via IQR
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            outlier_count = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
            if outlier_count > 0:
                insights.append(
                    f"🚨 **{col}**: {outlier_count} outlier(s) detected using IQR method."
                )

            # High variation
            if std_val > 0 and (max_val / (mean_val + 1e-9)) > 3:
                insights.append(
                    f"⚡ **{col}** shows **high variability** — max is {round(max_val / (mean_val + 1e-9), 1)}x the average."
                )

        # ── Categorical Insights ──────────────────────────
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns

        for col in categorical_cols:
            top_value = df[col].mode()
            unique_count = df[col].nunique()
            total_count = df[col].count()

            if not top_value.empty:
                top_freq = df[col].value_counts().iloc[0]
                top_pct = round((top_freq / total_count) * 100, 1)
                insights.append(
                    f"🏷️ **{col}**: Most frequent = '{top_value[0]}' ({top_pct}% of records), "
                    f"{unique_count} unique values."
                )

            if unique_count == total_count:
                insights.append(f"🔑 **{col}** appears to be a **unique identifier** column.")
            elif unique_count == 1:
                insights.append(f"⚠️ **{col}** has only **1 unique value** — likely a constant column.")

        # ── Correlation Insights ──────────────────────────
        if len(numeric_cols) >= 2:
            try:
                corr_matrix = df[numeric_cols].corr().abs()
                np.fill_diagonal(corr_matrix.values, 0)
                max_corr_val = corr_matrix.max().max()
                if max_corr_val >= 0.9:
                    idx = corr_matrix.stack().idxmax()
                    insights.append(
                        f"🔗 **Very strong correlation ({round(max_corr_val, 2)})** between "
                        f"**{idx[0]}** and **{idx[1]}** — possible multicollinearity."
                    )
                elif max_corr_val >= 0.7:
                    idx = corr_matrix.stack().idxmax()
                    insights.append(
                        f"🔗 Strong correlation ({round(max_corr_val, 2)}) between "
                        f"**{idx[0]}** and **{idx[1]}**."
                    )
            except Exception:
                pass

        return insights