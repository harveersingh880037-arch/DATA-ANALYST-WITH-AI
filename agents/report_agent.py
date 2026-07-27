"""
FILE: agents/report_agent.py
PURPOSE: Rich PDF Report Generator using ReportLab
ENHANCED: Professional styling, dataset overview table, insights, recommendations,
          summary statistics table, and proper formatting.
"""

import os
import datetime
import pandas as pd

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ── Colour palette ────────────────────────────────────────────────────────────
PURPLE   = colors.HexColor("#7C3AED")
DARK_BG  = colors.HexColor("#1E1B4B")
SUCCESS  = colors.HexColor("#10B981")
WARNING  = colors.HexColor("#F59E0B")
DANGER   = colors.HexColor("#EF4444")
INFO     = colors.HexColor("#3B82F6")
LIGHT_BG = colors.HexColor("#F5F3FF")
GREY     = colors.HexColor("#6B7280")


def _build_styles():
    base = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontSize=26,
            textColor=PURPLE,
            spaceAfter=8,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontSize=11,
            textColor=GREY,
            spaceAfter=4,
            alignment=TA_CENTER,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontSize=16,
            textColor=PURPLE,
            spaceAfter=6,
            spaceBefore=14,
            fontName="Helvetica-Bold",
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontSize=13,
            textColor=INFO,
            spaceAfter=4,
            spaceBefore=10,
            fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontSize=10,
            textColor=colors.black,
            spaceAfter=4,
            leading=15,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontSize=10,
            textColor=colors.black,
            spaceAfter=3,
            leftIndent=16,
            leading=14,
        ),
        "footer": ParagraphStyle(
            "Footer",
            parent=base["Normal"],
            fontSize=8,
            textColor=GREY,
            alignment=TA_CENTER,
        ),
    }
    return styles


def _divider():
    return HRFlowable(
        width="100%", thickness=1,
        color=PURPLE, spaceAfter=8, spaceBefore=4,
    )


def _make_table(data, col_widths=None, header_bg=PURPLE, header_fg=colors.white):
    """Helper to build a styled table."""
    if col_widths is None:
        col_widths = [2.5 * inch] * len(data[0])

    table = Table(data, colWidths=col_widths, repeatRows=1)
    style = TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),   header_bg),
        ("TEXTCOLOR",    (0, 0), (-1, 0),   header_fg),
        ("FONTNAME",     (0, 0), (-1, 0),   "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, 0),   10),
        ("ALIGN",        (0, 0), (-1, -1),  "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1),  "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("FONTSIZE",     (0, 1), (-1, -1),  9),
        ("GRID",         (0, 0), (-1, -1),  0.5, colors.HexColor("#D1D5DB")),
        ("TOPPADDING",   (0, 0), (-1, -1),  5),
        ("BOTTOMPADDING",(0, 0), (-1, -1),  5),
    ])
    table.setStyle(style)
    return table


class ReportAgent:

    @staticmethod
    def create_report(
        file_path,
        insights,
        recommendations,
        df=None,
        quality_report=None,
        stats_df=None,
        filename=None,
    ):
        """
        Generates a professional PDF report.
        Args:
            file_path    : output path for PDF
            insights     : list of insight strings
            recommendations : list of recommendation strings
            df           : optional — original DataFrame for overview table
            quality_report  : optional — dict from DataQuality.check_quality()
            stats_df     : optional — DataFrame from StatisticalAnalysis.generate_statistics()
            filename     : original file name (shown in report header)
        Returns:
            file_path
        """
        # Ensure reports directory exists
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)

        doc = SimpleDocTemplate(
            file_path,
            pagesize=A4,
            rightMargin=0.75 * inch,
            leftMargin=0.75 * inch,
            topMargin=0.75 * inch,
            bottomMargin=0.75 * inch,
        )

        styles = _build_styles()
        elements = []
        now = datetime.datetime.now().strftime("%d %B %Y, %H:%M")

        # ── Cover ──────────────────────────────────────────────
        elements.append(Spacer(1, 0.4 * inch))
        elements.append(Paragraph("📊 AI Data Analysis Report", styles["title"]))
        elements.append(Paragraph(f"Generated on {now}", styles["subtitle"]))
        if filename:
            elements.append(Paragraph(f"File: {filename}", styles["subtitle"]))
        elements.append(Spacer(1, 0.2 * inch))
        elements.append(_divider())

        # ── Dataset Overview ───────────────────────────────────
        if df is not None:
            elements.append(Paragraph("1. Dataset Overview", styles["h1"]))

            overview_data = [
                ["Metric", "Value"],
                ["Total Rows",      f"{df.shape[0]:,}"],
                ["Total Columns",   f"{df.shape[1]}"],
                ["Numeric Columns", f"{len(df.select_dtypes(include=['number']).columns)}"],
                ["Categorical Cols",f"{len(df.select_dtypes(include=['object','category']).columns)}"],
                ["Total Cells",     f"{df.shape[0] * df.shape[1]:,}"],
            ]
            if quality_report:
                overview_data += [
                    ["Missing Values",  f"{quality_report.get('missing_values', 'N/A')}"],
                    ["Duplicate Rows",  f"{quality_report.get('duplicate_rows', 'N/A')}"],
                    ["Quality Score",   f"{quality_report.get('quality_score', 'N/A')}%"],
                ]

            elements.append(_make_table(overview_data, col_widths=[2.8*inch, 3*inch]))
            elements.append(Spacer(1, 0.15 * inch))

            # Column list
            elements.append(Paragraph("Columns in Dataset:", styles["h2"]))
            col_list = ", ".join(df.columns.tolist())
            elements.append(Paragraph(col_list, styles["body"]))
            elements.append(Spacer(1, 0.1 * inch))
            elements.append(_divider())

        # ── Statistical Summary ────────────────────────────────
        if stats_df is not None and not stats_df.empty:
            elements.append(Paragraph("2. Statistical Summary", styles["h1"]))
            elements.append(Paragraph(
                "Key statistics for all numeric columns:",
                styles["body"]
            ))

            # Limit columns shown
            show_cols = ["Mean", "Median", "Std Dev", "Minimum", "Maximum", "Missing Values"]
            disp = stats_df[[c for c in show_cols if c in stats_df.columns]].reset_index()
            disp.columns = ["Column"] + [c for c in show_cols if c in stats_df.columns]

            table_data = [list(disp.columns)]
            for _, row in disp.iterrows():
                table_data.append([str(v) for v in row.values])

            n_cols = len(table_data[0])
            col_w = (6.5 * inch) / n_cols
            elements.append(_make_table(table_data, col_widths=[col_w] * n_cols))
            elements.append(Spacer(1, 0.1 * inch))
            elements.append(_divider())

        # ── AI Insights ───────────────────────────────────────
        elements.append(Paragraph("3. AI Insights", styles["h1"]))
        elements.append(Paragraph(
            "The following insights were automatically generated by analysing your data:",
            styles["body"]
        ))
        elements.append(Spacer(1, 0.05 * inch))

        # Strip markdown bold markers (**text**) for PDF
        import re
        def clean_md(text):
            return re.sub(r"\*\*(.*?)\*\*", r"\1", str(text))

        for i, insight in enumerate(insights, 1):
            elements.append(Paragraph(f"• {clean_md(insight)}", styles["bullet"]))

        elements.append(Spacer(1, 0.1 * inch))
        elements.append(_divider())

        # ── Recommendations ───────────────────────────────────
        elements.append(Paragraph("4. Recommendations", styles["h1"]))
        elements.append(Paragraph(
            "Actionable recommendations to improve data quality and analysis:",
            styles["body"]
        ))
        elements.append(Spacer(1, 0.05 * inch))

        for rec in recommendations:
            elements.append(Paragraph(f"→ {clean_md(rec)}", styles["bullet"]))

        elements.append(Spacer(1, 0.15 * inch))
        elements.append(_divider())

        # ── Footer ────────────────────────────────────────────
        elements.append(Spacer(1, 0.3 * inch))
        elements.append(Paragraph(
            "Generated by Agentic AI Data Analyst  •  Powered by Python & ReportLab",
            styles["footer"]
        ))

        doc.build(elements)
        return file_path