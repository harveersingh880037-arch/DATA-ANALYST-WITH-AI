"""
FILE: dashboards/executive_dashboard.py
PURPOSE: Executive Dashboard — Rich Summary View
ENHANCED: Quality gauge, detailed metrics, mini charts, color-coded scores.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def _quality_color(score):
    if score >= 90:
        return "normal"
    elif score >= 70:
        return "off"
    else:
        return "inverse"


class ExecutiveDashboard:

    @staticmethod
    def show(df, quality_report, insights):
        """
        Renders the full Executive Dashboard.
        """
        st.markdown(
            "<h2 style='color:#7C3AED;'>📊 Executive Dashboard</h2>",
            unsafe_allow_html=True,
        )

        # ── Row 1: Key Metrics ────────────────────────────
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("📋 Total Rows",    f"{df.shape[0]:,}")
        col2.metric("📑 Total Columns", f"{df.shape[1]}")
        col3.metric(
            "🚫 Missing Values",
            quality_report["missing_values"],
            delta=None,
        )
        col4.metric(
            "🔁 Duplicate Rows",
            quality_report.get("duplicate_rows", "N/A"),
        )

        st.markdown("---")

        # ── Row 2: Quality Score Gauge ────────────────────
        score = quality_report.get("quality_score", 0)
        col_g, col_info = st.columns([1, 2])

        with col_g:
            gauge_color = (
                "#10B981" if score >= 90
                else "#F59E0B" if score >= 70
                else "#EF4444"
            )
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": "Data Quality Score", "font": {"size": 15}},
                number={"suffix": "%", "font": {"size": 28}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar":  {"color": gauge_color},
                    "steps": [
                        {"range": [0, 70],  "color": "rgba(239,68,68,0.15)"},
                        {"range": [70, 90], "color": "rgba(245,158,11,0.15)"},
                        {"range": [90,100], "color": "rgba(16,185,129,0.15)"},
                    ],
                },
            ))
            fig_gauge.update_layout(
                height=240,
                template="plotly_dark",
                margin=dict(t=50, b=10, l=20, r=20),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_info:
            st.markdown("#### 📊 Column Types Breakdown")
            numeric_count     = len(df.select_dtypes(include=["number"]).columns)
            categorical_count = len(df.select_dtypes(include=["object","category"]).columns)
            datetime_count    = len(df.select_dtypes(include=["datetime"]).columns)
            other_count       = df.shape[1] - numeric_count - categorical_count - datetime_count

            type_data = {"Type": [], "Count": []}
            if numeric_count:
                type_data["Type"].append("Numeric")
                type_data["Count"].append(numeric_count)
            if categorical_count:
                type_data["Type"].append("Categorical")
                type_data["Count"].append(categorical_count)
            if datetime_count:
                type_data["Type"].append("Datetime")
                type_data["Count"].append(datetime_count)
            if other_count > 0:
                type_data["Type"].append("Other")
                type_data["Count"].append(other_count)

            fig_bar = px.bar(
                type_data, x="Type", y="Count",
                color="Type",
                template="plotly_dark",
                color_discrete_sequence=["#7C3AED","#10B981","#3B82F6","#F59E0B"],
                title="Column Type Distribution",
            )
            fig_bar.update_layout(
                height=220,
                showlegend=False,
                margin=dict(t=40, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")

        # ── Row 3: Missing Values per Column ─────────────
        missing_per_col = df.isnull().sum()
        missing_per_col = missing_per_col[missing_per_col > 0]

        if len(missing_per_col) > 0:
            st.markdown("#### 🚫 Missing Values by Column")
            miss_df = missing_per_col.reset_index()
            miss_df.columns = ["Column", "Missing Count"]
            miss_df["Missing %"] = (miss_df["Missing Count"] / df.shape[0] * 100).round(2)

            fig_miss = px.bar(
                miss_df, x="Column", y="Missing %",
                title="Missing Values (%) by Column",
                template="plotly_dark",
                color="Missing %",
                color_continuous_scale="Reds",
                text="Missing Count",
            )
            fig_miss.update_layout(height=320)
            st.plotly_chart(fig_miss, use_container_width=True)
        else:
            st.success("✅ No missing values in any column!")

        st.markdown("---")

        # ── Row 4: Key Insights ───────────────────────────
        st.markdown("#### 🧠 Key Insights (Top 8)")
        for item in insights[:8]:
            st.info(item)

        st.markdown("---")

        # ── Row 5: Quick Stats Table ──────────────────────
        numeric_df = df.select_dtypes(include=["number"])
        if not numeric_df.empty:
            st.markdown("#### 📈 Quick Numeric Statistics")
            quick_stats = numeric_df.describe().T[["mean","std","min","50%","max"]].round(3)
            quick_stats.columns = ["Mean","Std Dev","Min","Median","Max"]
            st.dataframe(quick_stats, use_container_width=True)