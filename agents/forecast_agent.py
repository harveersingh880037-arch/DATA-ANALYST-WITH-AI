"""
FILE: agents/forecast_agent.py
PURPOSE: Time Series Forecasting Agent
ENHANCED: Now does actual forecasting with Moving Average + Linear Regression.
          Previously only detected column types — not actual forecasting.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression


class ForecastAgent:

    @staticmethod
    def detect_forecast_columns(df):
        """Detect which columns are suitable for forecasting."""
        date_cols = []
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()

        for col in df.columns:
            if col in numeric_cols:
                continue
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                if converted.notna().sum() > len(df) * 0.5:
                    date_cols.append(col)
            except Exception:
                pass

        # Also check if date/time/year/month is in column name
        for col in df.columns:
        	if any(kw in col.lower() for kw in ["date", "time", "year", "month", "day", "week"]):
        		if col not in date_cols and col not in numeric_cols:
        			date_cols.append(col)

        return {
            "date_columns":    date_cols,
            "numeric_columns": numeric_cols,
        }

    @staticmethod
    def run_forecast(df, date_col, value_col, periods=30):
        """
        Runs a forecasting pipeline:
        1. Parse dates
        2. Aggregate by date
        3. Apply Moving Average smoothing
        4. Fit Linear Regression trend
        5. Predict next `periods` days
        Returns (historical_df, forecast_df, summary_dict)
        """
        try:
            work = df[[date_col, value_col]].dropna().copy()
            work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
            work = work.dropna(subset=[date_col])
            work = work.sort_values(date_col)
            work = work.groupby(date_col)[value_col].mean().reset_index()

            if len(work) < 5:
                return None, None, {"error": "Not enough data for forecasting (need at least 5 data points)."}

            # Moving average (window = min(7, half of data))
            window = min(7, max(2, len(work) // 2))
            work["MA"] = work[value_col].rolling(window=window, min_periods=1).mean()

            # Linear regression on ordinal dates
            work["ordinal"] = work[date_col].map(lambda d: d.toordinal())
            X = work[["ordinal"]].values
            y = work[value_col].values
            model = LinearRegression()
            model.fit(X, y)

            # Future dates
            last_date = work[date_col].max()
            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=periods,
                freq="D",
            )
            future_ordinals = np.array([d.toordinal() for d in future_dates]).reshape(-1, 1)
            forecast_values = model.predict(future_ordinals)

            # Confidence band using residual std
            residuals = y - model.predict(X)
            std_error = float(np.std(residuals))

            forecast_df = pd.DataFrame({
                date_col:   future_dates,
                "Forecast": np.round(forecast_values, 4),
                "Lower":    np.round(forecast_values - 1.96 * std_error, 4),
                "Upper":    np.round(forecast_values + 1.96 * std_error, 4),
            })

            summary = {
                "trend_slope":    round(float(model.coef_[0]) * 30, 4),  # monthly trend
                "r_squared":      round(float(model.score(X, y)), 4),
                "std_error":      round(std_error, 4),
                "last_value":     round(float(work[value_col].iloc[-1]), 4),
                "forecast_end":   round(float(forecast_values[-1]), 4),
                "direction":      "📈 Upward" if model.coef_[0] > 0 else "📉 Downward",
                "periods":        periods,
                "moving_avg_window": window,
            }

            return work, forecast_df, summary

        except Exception as e:
            return None, None, {"error": str(e)}

    @staticmethod
    def make_forecast_chart(historical_df, forecast_df, date_col, value_col):
        """Creates a combined historical + forecast Plotly chart."""
        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=historical_df[date_col],
            y=historical_df[value_col],
            mode="lines",
            name="Historical",
            line=dict(color="#3B82F6", width=2),
        ))

        # Moving average line (if present)
        if "MA" in historical_df.columns:
            fig.add_trace(go.Scatter(
                x=historical_df[date_col],
                y=historical_df["MA"],
                mode="lines",
                name=f"Moving Average",
                line=dict(color="#10B981", width=1.5, dash="dot"),
            ))

        # Confidence band
        fig.add_trace(go.Scatter(
            x=list(forecast_df[date_col]) + list(forecast_df[date_col][::-1]),
            y=list(forecast_df["Upper"]) + list(forecast_df["Lower"][::-1]),
            fill="toself",
            fillcolor="rgba(124,58,237,0.15)",
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Confidence Band",
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast_df[date_col],
            y=forecast_df["Forecast"],
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#F59E0B", width=2, dash="dash"),
            marker=dict(size=5, color="#F59E0B"),
        ))

        fig.update_layout(
            title=f"📈 Forecast — {value_col} (Next {len(forecast_df)} Days)",
            template="plotly_dark",
            height=500,
            xaxis_title=date_col,
            yaxis_title=value_col,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
        )

        return fig