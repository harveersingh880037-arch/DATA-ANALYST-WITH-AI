"""
FILE: dashboards/dashboard.py
PURPOSE: Sidebar Navigation
"""

import streamlit as st


class Dashboard:

    @staticmethod
    def sidebar():
        st.sidebar.title("📊 Navigation")
        st.sidebar.markdown("---")

        page = st.sidebar.radio(
            "Go to",
            [
                "Executive Dashboard",
                "Overview",
                "Data Quality",
                "EDA",
                "Visualizations",
                "Correlation",
                "Outliers",
                "Insights",
                "Forecasting",
                "AutoML",
                "Chat with Data",
                "Reports",
            ]
        )

        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔑 Agentic AI Settings")
        api_key = st.sidebar.text_input("Gemini API Key", type="password", placeholder="Paste your Gemini key here...")
        if api_key:
            st.session_state["gemini_api_key"] = api_key
            st.sidebar.success("✅ Agentic AI Unlocked!")
        else:
            st.sidebar.info("💡 Tip: Get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey) in 1 minute to unlock AI powers!")

        st.sidebar.markdown("---")
        st.sidebar.markdown(
            "**Agentic AI Data Analyst**\n\n"
            "Upload karo → Analyze karo → AI se Chat karo!"
        )

        return page