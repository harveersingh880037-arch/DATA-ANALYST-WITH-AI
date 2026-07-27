"""
FILE: utils/statistical_analysis.py
PURPOSE: Advanced Statistics Engine
BUG FIX: Dictionary keys were weirdly indented (nested inside "Mean" key).
         Fixed to a flat, clean dictionary structure.
"""

import pandas as pd
import numpy as np
from scipy import stats


class StatisticalAnalysis:

    @staticmethod
    def generate_statistics(df):
        """
        Returns a DataFrame with comprehensive statistics for each numeric column.
        Includes: Mean, Median, Mode, Variance, Std Dev, Skewness, Kurtosis,
                  Min, Max, Range, Q1, Q2, Q3, IQR, Missing Values, % Missing.
        """
        numeric_df = df.select_dtypes(include=["number"])
        results = {}

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            q1 = series.quantile(0.25)
            q2 = series.quantile(0.50)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            missing = numeric_df[col].isnull().sum()
            total = len(numeric_df[col])

            mode_vals = series.mode()
            mode_val = round(float(mode_vals.iloc[0]), 4) if not mode_vals.empty else None

            results[col] = {
                "Mean":           round(float(series.mean()), 4),
                "Median":         round(float(series.median()), 4),
                "Mode":           mode_val,
                "Std Dev":        round(float(series.std()), 4),
                "Variance":       round(float(series.var()), 4),
                "Skewness":       round(float(series.skew()), 4),
                "Kurtosis":       round(float(series.kurt()), 4),
                "Minimum":        round(float(series.min()), 4),
                "Maximum":        round(float(series.max()), 4),
                "Range":          round(float(series.max() - series.min()), 4),
                "Q1 (25%)":       round(float(q1), 4),
                "Median (Q2)":    round(float(q2), 4),
                "Q3 (75%)":       round(float(q3), 4),
                "IQR":            round(float(iqr), 4),
                "Missing Values": int(missing),
                "Missing %":      round((missing / total) * 100, 2) if total > 0 else 0,
            }

        return pd.DataFrame(results).T

    @staticmethod
    def normality_test(df):
        """
        Runs Shapiro-Wilk normality test on numeric columns.
        Returns DataFrame with p-value and normality verdict.
        """
        numeric_df = df.select_dtypes(include=["number"])
        results = {}

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) < 3:
                continue
            # Use up to 5000 samples for speed
            sample = series.sample(min(5000, len(series)), random_state=42)
            try:
                stat, p_val = stats.shapiro(sample)
                results[col] = {
                    "Shapiro Stat": round(float(stat), 4),
                    "p-value":      round(float(p_val), 4),
                    "Normal?":      "✅ Yes" if p_val > 0.05 else "❌ No",
                }
            except Exception:
                results[col] = {
                    "Shapiro Stat": None,
                    "p-value":      None,
                    "Normal?":      "⚠️ Error",
                }

        return pd.DataFrame(results).T if results else pd.DataFrame()