"""
FILE: agents/recommendation_agent.py
PURPOSE: Smart Recommendation Generator
ENHANCED: More specific, actionable recommendations based on data characteristics.
"""

import pandas as pd
import numpy as np


class RecommendationAgent:

    @staticmethod
    def generate_recommendations(df):
        """
        Generates actionable recommendations based on dataset characteristics.
        Uses Agentic AI (Gemini) if enabled, otherwise falls back to heuristics.
        """
        from agents.llm_agent import LLMAgent
        
        if LLMAgent.is_ai_enabled():
            try:
                stats_df = df.describe(include='all').T.to_string()
                head_df = df.head().to_string()
                llm_response = LLMAgent.generate_recommendations(stats_df, head_df)
                if llm_response:
                    recs = [line.strip().lstrip('-').lstrip('*').strip() for line in llm_response.split('\n') if line.strip()]
                    recs = [r for r in recs if r and len(r) > 10]
                    if recs:
                        return recs
            except Exception as e:
                pass # Fallback to heuristics

        recommendations = []

        numeric_cols = df.select_dtypes(include=["number"]).columns
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns

        # ── Missing Values ────────────────────────────────
        missing_total = df.isnull().sum().sum()
        total_cells = df.shape[0] * df.shape[1]
        missing_pct = (missing_total / total_cells * 100) if total_cells > 0 else 0

        if missing_pct > 30:
            recommendations.append(
                "🚨 **Critical**: Over 30% data is missing. Consider collecting more data or dropping heavily missing columns."
            )
        elif missing_pct > 5:
            recommendations.append(
                f"⚠️ **{round(missing_pct,1)}% missing values** detected. Use mean/median imputation for numeric columns "
                "and mode/constant for categorical. Consider using 'Clean Dataset' option."
            )
        elif missing_pct > 0:
            recommendations.append(
                "💡 Minor missing values detected. Use the **Data Quality → Clean Dataset** button to auto-fill them."
            )

        # ── Duplicate Rows ────────────────────────────────
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            recommendations.append(
                f"🔁 **{dup_count} duplicate rows** found. Remove them to avoid skewed analysis results."
            )

        # ── Numeric Column Recommendations ────────────────
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) == 0:
                continue

            skew = series.skew()
            mean_val = series.mean()
            max_val = series.max()

            # High skewness
            if abs(skew) > 2:
                direction = "right" if skew > 0 else "left"
                recommendations.append(
                    f"📊 **{col}** is heavily skewed {direction} (skew={round(skew,2)}). "
                    "Consider log or square-root transformation for better analysis."
                )

            # Extreme max vs mean
            if mean_val > 0 and max_val > mean_val * 5:
                recommendations.append(
                    f"⚡ **{col}** has extreme outliers (max is {round(max_val/mean_val,1)}x the mean). "
                    "Investigate these extreme values — they may indicate data entry errors."
                )

            # All zeros
            if series.sum() == 0:
                recommendations.append(
                    f"⚠️ **{col}** contains all zeros — this column may not carry useful information."
                )

            # Low variance
            if series.std() < 1e-6:
                recommendations.append(
                    f"⚠️ **{col}** has near-zero variance — it may be a constant and can be dropped."
                )

        # ── Categorical Column Recommendations ───────────
        for col in categorical_cols:
            unique_count = df[col].nunique()
            total_count = df[col].count()

            if unique_count == total_count:
                recommendations.append(
                    f"🔑 **{col}** has all unique values — likely an ID column. Consider dropping for modeling."
                )
            elif unique_count > 50:
                recommendations.append(
                    f"🏷️ **{col}** has {unique_count} unique categories — consider grouping rare categories "
                    "into an 'Other' bucket for better analysis."
                )

            # Highly imbalanced
            if total_count > 0:
                top_freq_pct = df[col].value_counts().iloc[0] / total_count
                if top_freq_pct > 0.95:
                    recommendations.append(
                        f"⚠️ **{col}** is highly imbalanced — {round(top_freq_pct*100,1)}% of records "
                        "belong to one category. This may affect machine learning models."
                    )

        # ── Forecasting Readiness ─────────────────────────
        date_like = [
            col for col in df.columns
            if any(kw in col.lower() for kw in ["date", "time", "year", "month", "day"])
        ]
        if date_like and len(numeric_cols) > 0:
            recommendations.append(
                f"📈 **Forecasting Opportunity**: Date column '{date_like[0]}' detected. "
                "Visit the **Forecasting** page to predict future trends!"
            )

        # ── Correlation Recommendations ───────────────────
        if len(numeric_cols) >= 2:
            try:
                corr_matrix = df[numeric_cols].corr().abs()
                np.fill_diagonal(corr_matrix.values, 0)
                high_corr_pairs = []
                for i in range(len(corr_matrix.columns)):
                    for j in range(i + 1, len(corr_matrix.columns)):
                        val = corr_matrix.iloc[i, j]
                        if val > 0.9:
                            high_corr_pairs.append(
                                (corr_matrix.columns[i], corr_matrix.columns[j], round(float(val), 3))
                            )
                if high_corr_pairs:
                    for c1, c2, v in high_corr_pairs[:3]:
                        recommendations.append(
                            f"🔗 **{c1}** and **{c2}** are highly correlated ({v}). "
                            "Consider dropping one if building a predictive model."
                        )
            except Exception:
                pass

        # ── General ──────────────────────────────────────
        if len(recommendations) == 0:
            recommendations.append(
                "✅ Dataset looks **healthy** — no major issues detected. Ready for deep analysis!"
            )

        recommendations.append(
            "📄 Generate a **PDF Report** from the Reports page to share your findings professionally."
        )

        return recommendations