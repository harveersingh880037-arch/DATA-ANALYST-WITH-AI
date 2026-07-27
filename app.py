"""
FILE: app.py
PURPOSE: Main Streamlit Application — Agentic AI Data Analyst
BUG FIXES:
  - Fixed broken indentation (if/elif blocks were completely misaligned)
  - All page blocks now properly nested inside `if uploaded_file is not None:`
  - Executive Dashboard page handled inside the file block
  - Report agent now receives df, quality_report, stats_df for richer PDF
  - Forecasting page now runs actual forecast + shows chart
  - Normality test added to EDA page
  - Correlation page now shows heatmap chart
  - Outlier page shows box plots per column
  - Full custom CSS styling for premium look
"""

import os
import streamlit as st

from agents.data_loader import DataLoader
from agents.data_quality import DataQuality, highlight_missing_values
from agents.data_cleaning import DataCleaning
from agents.eda_agent import EDAAgent
from agents.visualization_agent import VisualizationAgent
from agents.insight_agent import InsightAgent
from agents.recommendation_agent import RecommendationAgent
from agents.correlation_agent import CorrelationAgent
from agents.outlier_agent import OutlierAgent
from agents.forecast_agent import ForecastAgent
from agents.report_agent import ReportAgent
from agents.chart_selector_agent import ChartSelectorAgent
from agents.chat_agent import ChatAgent
from agents.automl_agent import AutoMLAgent

from dashboards.dashboard import Dashboard
from dashboards.executive_dashboard import ExecutiveDashboard

from utils.statistical_analysis import StatisticalAnalysis


# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="Agentic AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================
# CUSTOM CSS
# ==================================

st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0F0C29 0%, #302B63 50%, #24243E 100%);
        min-height: 100vh;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.95);
        border-right: 1px solid rgba(124, 58, 237, 0.3);
    }

    /* Title */
    h1 {
        background: linear-gradient(90deg, #7C3AED, #3B82F6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700 !important;
        font-size: 2.2rem !important;
    }

    h2, h3 {
        color: #A78BFA !important;
        font-weight: 600 !important;
    }

    /* Cards / containers */
    [data-testid="stMetric"] {
        background: rgba(124, 58, 237, 0.1);
        border: 1px solid rgba(124, 58, 237, 0.3);
        border-radius: 12px;
        padding: 16px !important;
        transition: all 0.3s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: #7C3AED;
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.25);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #7C3AED, #4F46E5) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.5rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.4) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(124, 58, 237, 0.5) !important;
    }

    /* Download button */
    .stDownloadButton > button {
        background: linear-gradient(135deg, #10B981, #059669) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
    }

    /* Success / Info / Warning boxes */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1) !important;
        border-left: 4px solid #10B981 !important;
        border-radius: 8px !important;
    }
    .stWarning {
        background: rgba(245, 158, 11, 0.1) !important;
        border-left: 4px solid #F59E0B !important;
        border-radius: 8px !important;
    }
    .stInfo {
        background: rgba(59, 130, 246, 0.1) !important;
        border-left: 4px solid #3B82F6 !important;
        border-radius: 8px !important;
    }
    .stError {
        background: rgba(239, 68, 68, 0.1) !important;
        border-left: 4px solid #EF4444 !important;
        border-radius: 8px !important;
    }

    /* Dataframe */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid rgba(124, 58, 237, 0.2);
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(124, 58, 237, 0.05) !important;
        border: 2px dashed rgba(124, 58, 237, 0.5) !important;
        border-radius: 16px !important;
        padding: 1rem !important;
    }

    /* Radio buttons in sidebar */
    [data-testid="stRadio"] > label {
        color: #C4B5FD !important;
        font-weight: 500 !important;
    }

    /* Divider */
    hr {
        border-color: rgba(124, 58, 237, 0.3) !important;
    }

    /* Selectbox */
    .stSelectbox > div > div {
        background: rgba(15, 12, 41, 0.8) !important;
        border-color: rgba(124, 58, 237, 0.5) !important;
        border-radius: 8px !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)


# ==================================
# HEADER
# ==================================

st.title("📊 Agentic AI Data Analyst")
st.markdown(
    "<p style='color:#A78BFA; font-size:1.05rem; margin-top:-10px;'>"
    "Upload your data → Get instant AI-powered analysis, insights, forecasts & reports"
    "</p>",
    unsafe_allow_html=True,
)
st.markdown("---")


# ==================================
# SIDEBAR NAVIGATION
# ==================================

page = Dashboard.sidebar()


# ==================================
# FILE UPLOAD
# ==================================

uploaded_file = st.file_uploader(
    "📂 Upload your CSV or Excel file",
    type=["csv", "xlsx", "xls"],
    help="Supported: CSV, Excel (.xlsx, .xls)",
)

if uploaded_file is None:
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align:center; padding: 3rem; background: rgba(124,58,237,0.05);
             border-radius: 20px; border: 1px dashed rgba(124,58,237,0.3);">
            <h2 style="color:#7C3AED;">👆 Upload a file to get started</h2>
            <p style="color:#A78BFA;">
                Support kiye jaate hain: CSV, Excel (.xlsx, .xls)<br>
                Data upload karo aur AI automatically analysis shuru kar dega!
            </p>
            <br>
            <table style="margin:auto; color:#C4B5FD; border-collapse:collapse;">
                <tr>
                    <td style="padding:8px;">📊 <b>Visualizations</b></td>
                    <td style="padding:8px;">🧠 <b>AI Insights</b></td>
                    <td style="padding:8px;">📈 <b>Forecasting</b></td>
                </tr>
                <tr>
                    <td style="padding:8px;">🔍 <b>EDA</b></td>
                    <td style="padding:8px;">🚨 <b>Outlier Detection</b></td>
                    <td style="padding:8px;">📄 <b>PDF Report</b></td>
                </tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ==================================
# MAIN APP (file is uploaded)
# ==================================

try:
    df = DataLoader.load_file(uploaded_file)
    st.success(f"✅ File **'{uploaded_file.name}'** uploaded successfully — {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ==================================
    # EXECUTIVE DASHBOARD
    # ==================================

    if page == "Executive Dashboard":
        quality_report = DataQuality.check_quality(df)
        insights       = InsightAgent.generate_insights(df)
        ExecutiveDashboard.show(df, quality_report, insights)

    # ==================================
    # OVERVIEW
    # ==================================

    elif page == "Overview":
        st.subheader("📋 Dataset Preview")
        st.dataframe(df, use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📋 Rows",     f"{df.shape[0]:,}")
        col2.metric("📑 Columns",  f"{df.shape[1]}")
        col3.metric("🔢 Numeric",  len(df.select_dtypes(include=["number"]).columns))
        col4.metric("🏷️ Categorical", len(df.select_dtypes(include=["object","category"]).columns))

        st.subheader("🗂️ Column Information")
        col_info_df = df.dtypes.reset_index()
        col_info_df.columns = ["Column", "Data Type"]
        col_info_df["Non-Null Count"] = df.count().values
        col_info_df["Null Count"]     = df.isnull().sum().values
        col_info_df["Unique Values"]  = df.nunique().values
        st.dataframe(col_info_df, use_container_width=True)

        st.subheader("🔍 Sample Data (First 10 Rows)")
        st.dataframe(df.head(10), use_container_width=True)

    # ==================================
    # DATA QUALITY
    # ==================================

    elif page == "Data Quality":
        quality_report = DataQuality.check_quality(df)

        st.subheader("📊 Data Quality Report")

        col1, col2, col3 = st.columns(3)
        col1.metric("🚫 Missing Values",  quality_report["missing_values"])
        col2.metric("🔁 Duplicate Rows",  quality_report["duplicate_rows"])
        score = quality_report["quality_score"]
        col3.metric(
            "⭐ Quality Score",
            f"{score}%",
            delta="Good" if score >= 90 else "Needs Attention" if score >= 70 else "Poor",
        )

        st.subheader("🚫 Missing Values by Column")
        missing_col_df = quality_report["column_missing"].reset_index()
        missing_col_df.columns = ["Column", "Missing Count"]
        missing_col_df["Missing %"] = (missing_col_df["Missing Count"] / df.shape[0] * 100).round(2)
        missing_col_df = missing_col_df[missing_col_df["Missing Count"] > 0]

        if missing_col_df.empty:
            st.success("✅ No missing values found in any column!")
        else:
            st.dataframe(missing_col_df, use_container_width=True)

        st.subheader("🔍 Data Preview with Missing Values Highlighted")
        styled_df = df.style.applymap(highlight_missing_values)
        st.dataframe(styled_df, use_container_width=True)

        st.subheader("🧹 Data Cleaning")
        st.write("Click below to auto-clean: removes duplicates, fills missing values (mean for numeric, mode for categorical).")

        if st.button("🧹 Clean Dataset"):
            cleaned_df = DataCleaning.clean_data(df)
            st.success(
                f"✅ Dataset cleaned! Rows: {len(df)} → {len(cleaned_df)} | "
                f"Missing values: {df.isnull().sum().sum()} → {cleaned_df.isnull().sum().sum()}"
            )
            st.dataframe(cleaned_df, use_container_width=True)
            st.session_state["cleaned_df"] = cleaned_df

    # ==================================
    # EDA
    # ==================================

    elif page == "EDA":
        analysis_df = st.session_state.get("cleaned_df", df)

        st.subheader("🔬 Exploratory Data Analysis")

        eda_summary = EDAAgent.generate_summary(analysis_df)

        col1, col2, col3 = st.columns(3)
        col1.metric("📋 Total Rows",    f"{eda_summary['total_rows']:,}")
        col2.metric("📑 Total Columns", eda_summary["total_columns"])
        col3.metric("🔢 Numeric Cols",  len(eda_summary["numeric_columns"]))

        st.subheader("📊 Basic Statistics")
        st.dataframe(eda_summary["statistics"], use_container_width=True)

        st.subheader("📈 Advanced Statistics Engine")
        st.info("Includes: Mean, Median, Mode, Std Dev, Variance, Skewness, Kurtosis, IQR, Missing Values %")

        advanced_stats = StatisticalAnalysis.generate_statistics(analysis_df)
        if not advanced_stats.empty:
            st.dataframe(advanced_stats, use_container_width=True)
        else:
            st.warning("No numeric columns found for advanced statistics.")

        st.subheader("🧪 Normality Test (Shapiro-Wilk)")
        st.info("p-value > 0.05 → Normally distributed  |  p-value ≤ 0.05 → Not normal")
        normality = StatisticalAnalysis.normality_test(analysis_df)
        if not normality.empty:
            st.dataframe(normality, use_container_width=True)
        else:
            st.warning("Not enough data for normality test.")

    # ==================================
    # VISUALIZATIONS
    # ==================================

    elif page == "Visualizations":
        analysis_df = st.session_state.get("cleaned_df", df)

        st.subheader("📊 Smart Visualizations")

        column_info = ChartSelectorAgent.analyze_columns(analysis_df)
        col1, col2 = st.columns(2)
        col1.write(f"🔢 **Numeric Columns:** {column_info['numeric']}")
        col2.write(f"🏷️ **Categorical Columns:** {column_info['categorical']}")

        charts = VisualizationAgent.create_charts(analysis_df)

        if not charts:
            st.warning("No charts could be generated. Please ensure your data has numeric or categorical columns.")
        else:
            st.info(f"✅ Generated **{len(charts)} charts** based on your data.")
            for i, chart in enumerate(charts):
                st.plotly_chart(chart, use_container_width=True)
                if (i + 1) % 2 == 0:
                    st.markdown("---")

    # ==================================
    # CORRELATION
    # ==================================

    elif page == "Correlation":
        analysis_df = st.session_state.get("cleaned_df", df)

        st.subheader("🔗 Correlation Analysis")

        corr_matrix = CorrelationAgent.generate_correlation(analysis_df)
        st.write("**Correlation Matrix** (values range from -1 to +1)")
        st.dataframe(corr_matrix, use_container_width=True)

        st.subheader("🔥 Correlation Heatmap")
        heatmap = CorrelationAgent.correlation_heatmap(analysis_df)
        if heatmap:
            st.plotly_chart(heatmap, use_container_width=True)

        st.subheader("ℹ️ How to Read Correlations")
        col1, col2, col3 = st.columns(3)
        col1.info("**+0.7 to +1.0** → Strong Positive Correlation")
        col2.warning("**-0.3 to +0.3** → Weak / No Correlation")
        col3.error("**-0.7 to -1.0** → Strong Negative Correlation")

    # ==================================
    # OUTLIERS
    # ==================================

    elif page == "Outliers":
        analysis_df = st.session_state.get("cleaned_df", df)

        st.subheader("🚨 Outlier Detection (IQR Method)")
        st.info("Outliers are defined as values below Q1-1.5×IQR or above Q3+1.5×IQR")

        outliers = OutlierAgent.detect_outliers(analysis_df)

        if not outliers:
            st.success("✅ No numeric columns found for outlier detection.")
        else:
            # Summary metrics
            cols = st.columns(min(4, len(outliers)))
            for i, (column, count) in enumerate(outliers.items()):
                cols[i % len(cols)].metric(
                    f"📦 {column}",
                    f"{count} outliers",
                    delta="⚠️ Found" if count > 0 else "✅ Clean",
                )

            st.markdown("---")

            # Box plots for each column
            st.subheader("📦 Box Plots")
            for col_name in outliers.keys():
                fig = OutlierAgent.outlier_boxplot(analysis_df, col_name)
                st.plotly_chart(fig, use_container_width=True)

            # Bounds table
            st.subheader("📊 Outlier Bounds by Column")
            bounds = OutlierAgent.get_outlier_bounds(analysis_df)
            bounds_df_data = {
                col: {
                    "Q1":    b["q1"],
                    "Q3":    b["q3"],
                    "Lower Bound": b["lower"],
                    "Upper Bound": b["upper"],
                    "Outliers":    outliers.get(col, 0),
                }
                for col, b in bounds.items()
            }
            import pandas as pd
            st.dataframe(pd.DataFrame(bounds_df_data).T, use_container_width=True)

    # ==================================
    # INSIGHTS
    # ==================================

    elif page == "Insights":
        analysis_df = st.session_state.get("cleaned_df", df)

        st.subheader("🧠 AI-Generated Insights")

        insights = InsightAgent.generate_insights(analysis_df)
        for insight in insights:
            st.info(insight)

        st.markdown("---")
        st.subheader("🎯 Actionable Recommendations")

        recommendations = RecommendationAgent.generate_recommendations(analysis_df)
        for rec in recommendations:
            st.warning(rec)

    # ==================================
    # FORECASTING
    # ==================================

    elif page == "Forecasting":
        st.subheader("📈 Time Series Forecasting")
        st.info("AI forecasting using Linear Regression trend + Moving Average smoothing with 95% Confidence Band.")

        forecast_info = ForecastAgent.detect_forecast_columns(df)

        st.write("📅 **Date Columns detected:**", forecast_info["date_columns"])
        st.write("🔢 **Numeric Columns detected:**", forecast_info["numeric_columns"])

        date_cols    = forecast_info["date_columns"]
        numeric_cols = forecast_info["numeric_columns"]

        if not date_cols or not numeric_cols:
            st.warning(
                "⚠️ Forecasting requires at least one Date column and one Numeric column.\n\n"
                "Make sure your dataset has a date/time column (e.g., 'Date', 'Month', 'Year') "
                "and at least one numeric column."
            )
        else:
            col1, col2, col3 = st.columns(3)
            date_col  = col1.selectbox("Select Date Column",    date_cols)
            value_col = col2.selectbox("Select Value Column",   numeric_cols)
            periods   = col3.slider("Forecast Periods (days)",  7, 365, 30)

            if st.button("🚀 Run Forecast"):
                with st.spinner("Running forecast..."):
                    historical_df, forecast_df, summary = ForecastAgent.run_forecast(
                        df, date_col, value_col, periods=periods
                    )

                if "error" in summary:
                    st.error(f"❌ Forecast failed: {summary['error']}")
                else:
                    # Summary metrics
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("📊 Last Value",       summary["last_value"])
                    c2.metric("🎯 Forecast End",      summary["forecast_end"])
                    c3.metric("📈 Trend Direction",   summary["direction"])
                    c4.metric("📐 R² Score",          summary["r_squared"])

                    # Forecast chart
                    fig = ForecastAgent.make_forecast_chart(
                        historical_df, forecast_df, date_col, value_col
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Forecast table
                    st.subheader("📋 Forecast Values Table")
                    st.dataframe(forecast_df, use_container_width=True)

                    # Download forecast CSV
                    csv_data = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Forecast CSV",
                        data=csv_data,
                        file_name=f"forecast_{value_col}.csv",
                        mime="text/csv",
                    )

    # ==================================
    # AUTOML
    # ==================================

    elif page == "AutoML":
        st.subheader("🤖 Automated Machine Learning (AutoML)")
        st.info("Train multiple AI models automatically and find the best one for your data.")

        analysis_df = st.session_state.get("cleaned_df", df)
        
        target_col = st.selectbox("🎯 Select Target Column to Predict:", analysis_df.columns)
        
        if st.button("🚀 Run AutoML Pipeline"):
            with st.spinner("Training models... This might take a moment."):
                res = AutoMLAgent.run_automl(analysis_df, target_col)
                
            if res["status"] == "error":
                st.error(f"❌ AutoML Failed: {res['message']}")
            else:
                st.success(f"✅ Training Complete! Task Type: **{res['task_type']}**")
                
                c1, c2 = st.columns(2)
                c1.metric("🏆 Best Model", res["best_model_name"])
                
                metric_name = "R² Score" if res["task_type"] == "Regression" else "Accuracy"
                c2.metric(f"📈 Best {metric_name}", res["best_score"])
                
                st.subheader("📊 Detailed Model Results")
                st.dataframe(res["results_df"], use_container_width=True)

    # ==================================
    # CHAT WITH DATA
    # ==================================

    elif page == "Chat with Data":
        st.subheader("💬 Chat with your Data (Agentic AI)")
        
        from agents.llm_agent import LLMAgent
        if not LLMAgent.is_ai_enabled():
            st.warning("⚠️ **Gemini API Key Required**\nPlease enter your API key in the sidebar to use the Chat feature.")
        else:
            if "chat_history" not in st.session_state:
                st.session_state.chat_history = []
                
            for role, msg in st.session_state.chat_history:
                if role == "User":
                    st.chat_message("user").write(msg)
                else:
                    st.chat_message("assistant").write(msg)
                    
            if prompt := st.chat_input("Ask a question about your dataset (e.g. 'What is the highest selling product?'):"):
                st.chat_message("user").write(prompt)
                
                with st.spinner("🧠 AI is analyzing..."):
                    analysis_df = st.session_state.get("cleaned_df", df)
                    response = ChatAgent.chat(prompt, analysis_df, st.session_state.chat_history)
                    
                st.chat_message("assistant").write(response)
                st.session_state.chat_history.append(("User", prompt))
                st.session_state.chat_history.append(("AI", response))

    # ==================================
    # REPORTS
    # ==================================

    elif page == "Reports":
        st.subheader("📄 Professional PDF Report")
        st.info(
            "Click below to generate a comprehensive PDF report including: "
            "Dataset Overview, Statistical Summary, AI Insights & Recommendations."
        )

        analysis_df = st.session_state.get("cleaned_df", df)

        insights         = InsightAgent.generate_insights(analysis_df)
        recommendations  = RecommendationAgent.generate_recommendations(analysis_df)
        quality_report   = DataQuality.check_quality(analysis_df)
        stats_df         = StatisticalAnalysis.generate_statistics(analysis_df)

        # Preview in app
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🧠 Insights Preview")
            for ins in insights[:5]:
                st.info(ins)
        with col2:
            st.subheader("🎯 Recommendations Preview")
            for rec in recommendations[:5]:
                st.warning(rec)

        st.markdown("---")

        if st.button("📄 Generate PDF Report"):
            report_path = os.path.join("reports", "AI_Data_Analysis_Report.pdf")
            os.makedirs("reports", exist_ok=True)

            with st.spinner("Generating professional PDF report..."):
                report_path = ReportAgent.create_report(
                    file_path       = report_path,
                    insights        = insights,
                    recommendations = recommendations,
                    df              = analysis_df,
                    quality_report  = quality_report,
                    stats_df        = stats_df,
                    filename        = uploaded_file.name,
                )

            st.success("✅ PDF Report generated successfully!")

            with open(report_path, "rb") as f:
                st.download_button(
                    label     = "📥 Download PDF Report",
                    data      = f,
                    file_name = "AI_Data_Analysis_Report.pdf",
                    mime      = "application/pdf",
                )

except Exception as e:
    st.error(f"❌ Error: {str(e)}")
    st.exception(e)