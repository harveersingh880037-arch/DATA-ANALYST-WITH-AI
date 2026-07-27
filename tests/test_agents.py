"""
FILE: tests/test_agents.py
PURPOSE: Basic unit tests for all agents
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import pytest

from agents.data_quality import DataQuality
from agents.data_cleaning import DataCleaning
from agents.eda_agent import EDAAgent
from agents.insight_agent import InsightAgent
from agents.recommendation_agent import RecommendationAgent
from agents.correlation_agent import CorrelationAgent
from agents.outlier_agent import OutlierAgent
from agents.forecast_agent import ForecastAgent
from agents.visualization_agent import VisualizationAgent
from utils.statistical_analysis import StatisticalAnalysis


# ── Sample DataFrames ─────────────────────────────────────────────────────────

def sample_df():
    np.random.seed(42)
    return pd.DataFrame({
        "sales":       np.random.randint(100, 1000, 50),
        "profit":      np.random.uniform(10, 200, 50),
        "region":      np.random.choice(["North", "South", "East", "West"], 50),
        "category":    np.random.choice(["A", "B", "C"], 50),
        "date":        pd.date_range("2023-01-01", periods=50, freq="W").astype(str),
    })


def df_with_missing():
    df = sample_df()
    df.loc[0:5, "sales"] = np.nan
    df.loc[10:12, "region"] = np.nan
    return df


def df_with_duplicates():
    df = sample_df()
    return pd.concat([df, df.iloc[:5]], ignore_index=True)


# ── DataQuality ───────────────────────────────────────────────────────────────

class TestDataQuality:

    def test_no_missing(self):
        df = sample_df()
        report = DataQuality.check_quality(df)
        assert report["missing_values"] == 0
        assert report["quality_score"] == 100.0

    def test_with_missing(self):
        df = df_with_missing()
        report = DataQuality.check_quality(df)
        assert report["missing_values"] > 0
        assert report["quality_score"] < 100.0

    def test_duplicates(self):
        df = df_with_duplicates()
        report = DataQuality.check_quality(df)
        assert report["duplicate_rows"] >= 5


# ── DataCleaning ──────────────────────────────────────────────────────────────

class TestDataCleaning:

    def test_removes_duplicates(self):
        df = df_with_duplicates()
        cleaned = DataCleaning.clean_data(df)
        assert cleaned.duplicated().sum() == 0

    def test_fills_missing(self):
        df = df_with_missing()
        cleaned = DataCleaning.clean_data(df)
        assert cleaned.isnull().sum().sum() == 0


# ── EDAAgent ─────────────────────────────────────────────────────────────────

class TestEDAAgent:

    def test_summary_keys(self):
        df = sample_df()
        summary = EDAAgent.generate_summary(df)
        assert "total_rows" in summary
        assert "total_columns" in summary
        assert "numeric_columns" in summary
        assert "statistics" in summary

    def test_row_count(self):
        df = sample_df()
        summary = EDAAgent.generate_summary(df)
        assert summary["total_rows"] == 50


# ── OutlierAgent ──────────────────────────────────────────────────────────────

class TestOutlierAgent:

    def test_returns_all_columns(self):
        """Bug fix test: return was inside loop before."""
        df = sample_df()
        outliers = OutlierAgent.detect_outliers(df)
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        assert len(outliers) == len(numeric_cols)  # Must return ALL columns

    def test_outlier_count_non_negative(self):
        df = sample_df()
        outliers = OutlierAgent.detect_outliers(df)
        for col, count in outliers.items():
            assert count >= 0


# ── CorrelationAgent ──────────────────────────────────────────────────────────

class TestCorrelationAgent:

    def test_generate_correlation(self):
        """Bug fix test: generate_correlation method must exist."""
        df = sample_df()
        corr = CorrelationAgent.generate_correlation(df)
        assert corr is not None
        assert not corr.empty

    def test_correlation_range(self):
        df = sample_df()
        corr = CorrelationAgent.generate_correlation(df)
        assert (corr.values >= -1.01).all()
        assert (corr.values <= 1.01).all()


# ── StatisticalAnalysis ───────────────────────────────────────────────────────

class TestStatisticalAnalysis:

    def test_generate_statistics(self):
        """Bug fix test: dict keys were misindented before."""
        df = sample_df()
        stats = StatisticalAnalysis.generate_statistics(df)
        assert not stats.empty
        assert "Mean" in stats.columns
        assert "Std Dev" in stats.columns
        assert "Skewness" in stats.columns

    def test_normality_test(self):
        df = sample_df()
        normality = StatisticalAnalysis.normality_test(df)
        assert "Normal?" in normality.columns


# ── InsightAgent ──────────────────────────────────────────────────────────────

class TestInsightAgent:

    def test_returns_list(self):
        df = sample_df()
        insights = InsightAgent.generate_insights(df)
        assert isinstance(insights, list)
        assert len(insights) > 0

    def test_contains_row_info(self):
        df = sample_df()
        insights = InsightAgent.generate_insights(df)
        joined = " ".join(insights)
        assert "50" in joined  # 50 rows


# ── RecommendationAgent ───────────────────────────────────────────────────────

class TestRecommendationAgent:

    def test_returns_list(self):
        df = sample_df()
        recs = RecommendationAgent.generate_recommendations(df)
        assert isinstance(recs, list)
        assert len(recs) > 0


# ── ForecastAgent ─────────────────────────────────────────────────────────────

class TestForecastAgent:

    def test_detect_columns(self):
        df = sample_df()
        info = ForecastAgent.detect_forecast_columns(df)
        assert "date_columns" in info
        assert "numeric_columns" in info

    def test_run_forecast(self):
        df = sample_df()
        hist, fore, summary = ForecastAgent.run_forecast(df, "date", "sales", periods=7)
        if "error" not in summary:
            assert fore is not None
            assert len(fore) == 7
            assert "Forecast" in fore.columns


# ── VisualizationAgent ────────────────────────────────────────────────────────

class TestVisualizationAgent:

    def test_returns_list(self):
        """Bug fix test: charts were never returned due to nesting bug."""
        df = sample_df()
        charts = VisualizationAgent.create_charts(df)
        assert isinstance(charts, list)
        assert len(charts) > 0  # Must return charts, not empty list


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
