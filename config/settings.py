# ==================================
# FILE: config/settings.py
# PURPOSE: App-level Configuration
# ==================================

APP_TITLE = "📊 Agentic AI Data Analyst"
APP_ICON = "📊"
APP_LAYOUT = "wide"

# Supported file types
SUPPORTED_FORMATS = ["csv", "xlsx", "xls"]

# Chart settings
MAX_CATEGORIES_PIE = 10
MAX_HISTOGRAM_COLS = 5
MAX_BOX_COLS = 5
CHART_HEIGHT = 450
CHART_TEMPLATE = "plotly_dark"

# Forecasting
FORECAST_PERIODS = 30
MOVING_AVG_WINDOW = 7

# Report
REPORT_FILENAME = "AI_Data_Analysis_Report.pdf"
REPORT_DIR = "reports"

# Quality thresholds
QUALITY_GOOD = 90
QUALITY_MEDIUM = 70

# Color palette
PRIMARY_COLOR = "#7C3AED"
SUCCESS_COLOR = "#10B981"
WARNING_COLOR = "#F59E0B"
DANGER_COLOR = "#EF4444"
INFO_COLOR = "#3B82F6"
