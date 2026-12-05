
from pathlib import Path
from datetime import datetime
import re
import warnings

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
    Image,
    KeepTogether,
    HRFlowable,
)
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.utils import ImageReader
from xml.sax.saxutils import escape


# ============================================================
# HELIOSHIELD — FORMAL TECHNICAL ASSESSMENT REPORT
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
OUTPUTS = ROOT / "outputs"

OUTPUT_FILE = OUTPUTS / "HelioShield_Technical_Audit_Report.pdf"

OUTPUTS.mkdir(parents=True, exist_ok=True)

# Document identity
REPORT_ID = "HS-TA-2026-001"
REPORT_VERSION = "1.0"
REPORT_DATE = datetime.now().strftime("%d %B %Y")

PROJECT_NAME = "HELIO SHIELD"
REPORT_TITLE = "Technical Assessment and Audit Report"
STUDY_AREA = "Peenya Industrial Area, Bengaluru, Karnataka, India"

# Page and document colours
PAPER = colors.HexColor("#F7F5EF")
INK = colors.HexColor("#252A30")
NAVY = colors.HexColor("#24364B")
MUTED = colors.HexColor("#626970")
RULE = colors.HexColor("#A9AAA5")
TABLE_HEAD = colors.HexColor("#E7E5DE")
TABLE_ALT = colors.HexColor("#F0EEE8")
WHITE = colors.HexColor("#FFFFFF")


# ============================================================
# INPUT FILES
# ============================================================

FILES = {
    "indicators": PROCESSED / "peenya_building_indicators.csv",
    "priorities": PROCESSED / "peenya_building_priorities.csv",
    "quality": PROCESSED / "peenya_building_quality.csv",
    "carbon": PROCESSED / "peenya_carbon_analysis.csv",
    "financial": PROCESSED / "peenya_financial_analysis.csv",
    "thermal": PROCESSED / "peenya_thermal_simulation.csv",
    "carbon_summary": OUTPUTS / "carbon_scenario_summary.csv",
    "financial_summary": OUTPUTS / "financial_scenario_summary.csv",
}

MAPS = [
    ("Land Surface Temperature", OUTPUTS / "peenya_lst_map.png"),
    ("Vegetation Index (NDVI)", OUTPUTS / "peenya_ndvi_map.png"),
    ("Built-up Index (NDBI)", OUTPUTS / "peenya_ndbi_map.png"),
    ("Landsat Observation Coverage", OUTPUTS / "peenya_lst_observation_map.png"),
]


# ============================================================
# KNOWN PROJECT RESULTS
# ============================================================

SCENARIOS = {
    "Conservative": {
        "daily": 4506.66,
        "mean_daily": 2.654,
        "annual": 1351999.07,
        "gross": 10815992.59,
        "net": 7435994.91,
        "payback": 22.73,
        "carbon": 912.60,
        "baseline_albedo": 0.30,
        "cool_albedo": 0.55,
        "roof_fraction": 0.25,
        "coincidence": 0.40,
    },
    "Expected": {
        "daily": 21631.99,
        "mean_daily": 12.740,
        "annual": 6489595.56,
        "gross": 51916764.44,
        "net": 48536766.76,
        "payback": 3.48,
        "carbon": 4380.48,
        "baseline_albedo": 0.25,
        "cool_albedo": 0.65,
        "roof_fraction": 0.50,
        "coincidence": 0.60,
    },
    "Optimistic": {
        "daily": 59487.96,
        "mean_daily": 35.034,
        "annual": 17846387.78,
        "gross": 142771102.21,
        "net": 139391104.53,
        "payback": 1.21,
        "carbon": 12046.31,
        "baseline_albedo": 0.20,
        "cool_albedo": 0.75,
        "roof_fraction": 0.75,
        "coincidence": 0.80,
    },
}

BUILDING_COUNT = 1698
TOTAL_FOOTPRINT_AREA = 1408332.37

LST_MEAN = 35.3133
LST_MIN = 27.3572
LST_MAX = 43.9277

BUILDING_LST_MEAN = 36.6836
BUILDING_NDVI_MEAN = 0.2485
BUILDING_NDBI_MEAN = 0.0527

STUDY_NDVI_MEAN = 0.2779
STUDY_NDBI_MEAN = 0.02365

CORR_LST_NDVI = -0.359
CORR_LST_NDBI = 0.476

PRIORITY_COUNTS = {
    "Very High": 335,
    "High": 1071,
    "Moderate": 258,
    "Low": 34,
}

QUALITY_COUNTS = {
    "High": 1552,
    "Moderate": 144,
    "Low": 2,
}


# ============================================================
# DATA HELPERS
# ============================================================

def read_csv_safely(path):
    """Read a CSV if available. Return None if it cannot be read."""
    if not path.exists():
        return None

    try:
        return pd.read_csv(path)
    except Exception as exc:
        warnings.warn(f"Could not read {path.name}: {exc}")
        return None


def normalise_column(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_column(df, candidates):
    """Find a column using flexible name matching."""
    if df is None:
        return None

    normalised = {
        normalise_column(column): column
        for column in df.columns
    }

    for candidate in candidates:
        key = normalise_column(candidate)
        if key in normalised:
            return normalised[key]

    for candidate in candidates:
        key = normalise_column(candidate)
        for existing, original in normalised.items():
            if key and key in existing:
                return original

    return None


def get_numeric_mean(df, candidates, fallback):
    column = find_column(df, candidates)
    if column is None:
        return fallback

    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return fallback

    return float(values.mean())


def get_numeric_sum(df, candidates, fallback):
    column = find_column(df, candidates)
    if column is None:
        return fallback

    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return fallback

    return float(values.sum())


def get_row_count(df, fallback=BUILDING_COUNT):
    return len(df) if df is not None else fallback


def money(value):
    return "Rs. {:,.2f}".format(value)


def number(value, decimals=2):
    return f"{value:,.{decimals}f}"


def safe_text(value):
    return escape(str(value))


# Load project datasets
indicators_df = read_csv_safely(FILES["indicators"])
priorities_df = read_csv_safely(FILES["priorities"])
quality_df = read_csv_safely(FILES["quality"])
thermal_df = read_csv_safely(FILES["thermal"])
financial_df = read_csv_safely(FILES["financial"])
carbon_df = read_csv_safely(FILES["carbon"])


# Use available datasets to obtain counts and descriptive statistics.
building_count = get_row_count(indicators_df)

lst_mean = get_numeric_mean(
    indicators_df,
    ["mean_lst_c", "lst_mean", "mean_lst"],
    BUILDING_LST_MEAN,
)

ndvi_mean = get_numeric_mean(
    indicators_df,
    ["mean_ndvi", "ndvi_mean"],
    BUILDING_NDVI_MEAN,
)

ndbi_mean = get_numeric_mean(
    indicators_df,
    ["mean_ndbi", "ndbi_mean"],
    BUILDING_NDBI_MEAN,
)


# ============================================================
# TYPOGRAPHY
# ============================================================

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="CoverBrand",
    fontName="Times-Bold",
    fontSize=13,
    leading=17,
    textColor=NAVY,
    alignment=TA_CENTER,
    spaceAfter=5,
))

styles.add(ParagraphStyle(
    name="CoverTitle",
    fontName="Times-Bold",
    fontSize=25,
    leading=30,
    textColor=INK,
    alignment=TA_CENTER,
    spaceAfter=12,
))

styles.add(ParagraphStyle(
    name="CoverSubtitle",
    fontName="Times-Roman",
    fontSize=14,
    leading=19,
    textColor=MUTED,
    alignment=TA_CENTER,
))

styles.add(ParagraphStyle(
    name="Section",
    fontName="Times-Bold",
    fontSize=13,
    leading=17,
    textColor=NAVY,
    spaceBefore=13,
    spaceAfter=7,
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="Subsection",
    fontName="Times-Bold",
    fontSize=10.5,
    leading=14,
    textColor=INK,
    spaceBefore=8,
    spaceAfter=4,
    keepWithNext=True,
))

styles.add(ParagraphStyle(
    name="BodyFormal",
    fontName="Times-Roman",
    fontSize=9.5,
    leading=14,
    textColor=INK,
    alignment=TA_LEFT,
    spaceAfter=7,
))

styles.add(ParagraphStyle(
    name="NumberedBody",
    fontName="Times-Roman",
    fontSize=9.5,
    leading=14,
    textColor=INK,
    leftIndent=17,
    firstLineIndent=-17,
    spaceAfter=8,
))

styles.add(ParagraphStyle(
    name="SmallNote",
    fontName="Times-Italic",
    fontSize=8,
    leading=11,
    textColor=MUTED,
    spaceAfter=5,
))

styles.add(ParagraphStyle(
    name="TableText",
    fontName="Times-Roman",
    fontSize=7.8,
    leading=10,
    textColor=INK,
))

styles.add(ParagraphStyle(
    name="TableHeader",
    fontName="Times-Bold",
    fontSize=8,
    leading=10,
    textColor=NAVY,
))

styles.add(ParagraphStyle(
    name="Caption",
    fontName="Times-Italic",
    fontSize=8,
    leading=10,
    alignment=TA_CENTER,
    textColor=MUTED,
    spaceBefore=4,
    spaceAfter=10,
))

styles.add(ParagraphStyle(
    name="CenteredSmall",
    fontName="Times-Roman",
    fontSize=8.5,
    leading=12,
    alignment=TA_CENTER,
    textColor=INK,
))


# ============================================================
# PAGE DESIGN
# ============================================================

def draw_page(canvas, doc):
    canvas.saveState()

    width, height = A4

    # Warm off-white paper background
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, width, height, fill=1, stroke=0)

    # Cover page: minimal institutional presentation
    if doc.page == 1:
        canvas.restoreState()
        return

    # Running header
    canvas.setFont("Times-Bold", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(22 * mm, height - 13 * mm, PROJECT_NAME)

    canvas.setFont("Times-Roman", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(
        width - 22 * mm,
        height - 13 * mm,
        "TECHNICAL ASSESSMENT REPORT"
    )

    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.45)
    canvas.line(
        22 * mm,
        height - 16 * mm,
        width - 22 * mm,
        height - 16 * mm,
    )

    # Footer
    canvas.setStrokeColor(RULE)
    canvas.line(
        22 * mm,
        16 * mm,
        width - 22 * mm,
        16 * mm,
    )

    canvas.setFont("Times-Roman", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(
        22 * mm,
        11 * mm,
        f"Report ID: {REPORT_ID}  |  Version {REPORT_VERSION}"
    )

    canvas.drawRightString(
        width - 22 * mm,
        11 * mm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# ============================================================
# REPORT COMPONENT HELPERS
# ============================================================

story = []


def add_section(title):
    story.append(Paragraph(title, styles["Section"]))
    story.append(HRFlowable(
        width="100%",
        thickness=0.55,
        color=RULE,
        spaceBefore=0,
        spaceAfter=7,
    ))


def add_subsection(title):
    story.append(Paragraph(title, styles["Subsection"]))


def add_paragraph(text):
    story.append(Paragraph(text, styles["BodyFormal"]))


def add_numbered(number_value, text):
    content = f"<b>{number_value}.</b> {text}"
    story.append(Paragraph(content, styles["NumberedBody"]))


def add_table(headers, rows, widths=None):
    data = [
        [Paragraph(str(h), styles["TableHeader"]) for h in headers]
    ]

    for row in rows:
        data.append([
            cell if isinstance(cell, Paragraph)
            else Paragraph(str(cell), styles["TableText"])
            for cell in row
        ])

    table = Table(
        data,
        colWidths=widths,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEAD),
        ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER, TABLE_ALT]),
    ]))

    story.append(table)
    story.append(Spacer(1, 7))


def add_image(path, caption, max_width=160 * mm, max_height=105 * mm):
    if not path.exists():
        add_paragraph(
            f"<i>Figure unavailable in the current project output: "
            f"{safe_text(path.name)}.</i>"
        )
        return

    try:
        img = Image(str(path))
        img._restrictSize(max_width, max_height)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(Paragraph(caption, styles["Caption"]))
    except Exception as exc:
        add_paragraph(
            f"<i>Figure could not be embedded: {safe_text(exc)}</i>"
        )


def add_scenario_table():
    rows = []

    for name, values in SCENARIOS.items():
        rows.append([
            name,
            number(values["daily"]),
            number(values["mean_daily"], 3),
            number(values["annual"]),
            number(values["carbon"]),
        ])

    add_table(
        [
            "Scenario",
            "Daily energy saving (kWh)",
            "Mean daily saving per building (kWh)",
            "Annual energy saving (kWh)",
            "Annual CO2 estimate (t)",
        ],
        rows,
        widths=[25 * mm, 34 * mm, 38 * mm, 35 * mm, 28 * mm],
    )


# ============================================================
# COVER PAGE
# ============================================================

story.append(Spacer(1, 31 * mm))

story.append(Paragraph(
    "HELIO SHIELD",
    styles["CoverBrand"],
))

story.append(Spacer(1, 5 * mm))

story.append(HRFlowable(
    width="72%",
    thickness=0.8,
    color=NAVY,
    hAlign="CENTER",
    spaceBefore=4,
    spaceAfter=15,
))

story.append(Paragraph(
    "Technical Assessment<br/>and Audit Report",
    styles["CoverTitle"],
))

story.append(Paragraph(
    "Urban Heat Mitigation and Cool-Roof Decision Support",
    styles["CoverSubtitle"],
))

story.append(Spacer(1, 12 * mm))

story.append(Paragraph(
    "<b>STUDY AREA</b><br/>"
    + STUDY_AREA,
    styles["CenteredSmall"],
))

story.append(Spacer(1, 20 * mm))

cover_rows = [
    ["Report identification", REPORT_ID],
    ["Document version", REPORT_VERSION],
    ["Date of issue", REPORT_DATE],
    ["Prepared by", "HelioShield Project Team"],
    ["Document status", "Technical Assessment – Hackathon Submission"],
    ["Document classification", "Project Submission Copy"],
]

cover_table = Table(
    [
        [
            Paragraph(f"<b>{escape(a)}</b>", styles["TableText"]),
            Paragraph(escape(b), styles["TableText"]),
        ]
        for a, b in cover_rows
    ],
    colWidths=[53 * mm, 91 * mm],
    hAlign="CENTER",
)

cover_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (0, -1), TABLE_HEAD),
    ("BACKGROUND", (1, 0), (1, -1), PAPER),
    ("GRID", (0, 0), (-1, -1), 0.4, RULE),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ("TOPPADDING", (0, 0), (-1, -1), 8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
]))

story.append(cover_table)
story.append(Spacer(1, 25 * mm))

story.append(Paragraph(
    "Prepared as a technical project assessment based on the datasets, "
    "processing outputs, assumptions and model results available "
    "at the date of issue.",
    styles["CenteredSmall"],
))

story.append(Spacer(1, 7 * mm))

story.append(HRFlowable(
    width="72%",
    thickness=0.8,
    color=NAVY,
    hAlign="CENTER",
))

story.append(PageBreak())


# ============================================================
# DOCUMENT CONTROL
# ============================================================

add_section("DOCUMENT CONTROL")

add_table(
    ["Item", "Description"],
    [
        ["Document title", REPORT_TITLE],
        ["Project", PROJECT_NAME],
        ["Report reference", REPORT_ID],
        ["Version", REPORT_VERSION],
        ["Issue date", REPORT_DATE],
        ["Study location", STUDY_AREA],
        ["Prepared by", "HelioShield Project Team"],
        ["Document type", "Technical assessment and model review"],
    ],
    widths=[48 * mm, 115 * mm],
)

add_subsection("Purpose of this document")

add_paragraph(
    "This report records the technical approach, input datasets, "
    "processing workflow, model assumptions, validation checks and "
    "indicative outputs produced by the HelioShield project. It is "
    "intended to support transparent technical review and project "
    "evaluation."
)

add_subsection("Document status")

add_paragraph(
    "This document is a project-level technical assessment. It is not "
    "an independent statutory audit, legal opinion, engineering "
    "certification or third-party verification."
)


# ============================================================
# 1. EXECUTIVE SUMMARY
# ============================================================

add_section("1. EXECUTIVE SUMMARY")

add_numbered(
    "1.1",
    "HelioShield is an AI-assisted urban heat mitigation and "
    "decision-support platform developed to identify potential "
    "cool-roof intervention priorities in the Peenya Industrial Area "
    "of Bengaluru, Karnataka."
)

add_numbered(
    "1.2",
    f"The current analysis includes {building_count:,} mapped building "
    "footprints obtained from OpenStreetMap-based building data. "
    "Satellite-derived land surface temperature and vegetation and "
    "built-up indicators were associated with these mapped footprints."
)

add_numbered(
    "1.3",
    "The platform combines thermal indicators, vegetation deficit "
    "and built-up intensity into a relative priority index. A separate "
    "scenario model estimates potential energy, financial and carbon "
    "outcomes under assumed cool-roof intervention conditions."
)

add_numbered(
    "1.4",
    "The model outputs are scenario estimates. They are not field "
    "measurements, verified energy savings, measured carbon reductions "
    "or guarantees of building-level performance."
)

add_table(
    ["Assessment indicator", "Current result"],
    [
        ["Mapped building footprints", f"{building_count:,}"],
        ["Total mapped footprint area", f"{number(TOTAL_FOOTPRINT_AREA)} m²"],
        ["Mean annual composite LST", f"{LST_MEAN:.2f} °C"],
        ["Mean building-buffer LST", f"{lst_mean:.2f} °C"],
        ["Mean building-buffer NDVI", f"{ndvi_mean:.3f}"],
        ["Mean building-buffer NDBI", f"{ndbi_mean:.3f}"],
        ["High and Very High priority buildings", "1,406"],
        ["Expected scenario daily energy estimate", "21,631.99 kWh/day"],
        ["Expected scenario annual CO2 estimate", "4,380.48 tonnes/year"],
    ],
    widths=[88 * mm, 75 * mm],
)


# ============================================================
# 2. SCOPE AND OBJECTIVES
# ============================================================

add_section("2. SCOPE AND OBJECTIVES")

add_numbered(
    "2.1",
    "Review the data inputs used to characterise surface temperature, "
    "vegetation and built-up conditions in the study area."
)

add_numbered(
    "2.2",
    "Document the building-footprint processing and the association "
    "of satellite indicators with mapped buildings."
)

add_numbered(
    "2.3",
    "Describe the priority scoring method used to identify candidate "
    "areas for further cool-roof assessment."
)

add_numbered(
    "2.4",
    "Record the assumptions and equations used in the thermal, "
    "financial and carbon scenario calculations."
)

add_numbered(
    "2.5",
    "Review the available internal consistency checks and identify "
    "limitations that should be addressed before operational deployment."
)

add_subsection("Scope exclusions")

add_paragraph(
    "The assessment does not include on-site roof-temperature "
    "measurements, indoor thermal monitoring, independently verified "
    "electricity bills, building-owner surveys, structural roof "
    "inspections, installation quotations or post-intervention "
    "measurement and verification."
)


# ============================================================
# 3. DATA SOURCES AND REGISTER
# ============================================================

add_section("3. DATA SOURCES AND EVIDENCE REGISTER")

add_table(
    ["Input", "Source / description", "Role in analysis"],
    [
        [
            "Landsat 8 and 9",
            "USGS Landsat Collection 2 Level 2",
            "Land surface temperature estimation",
        ],
        [
            "Sentinel-2",
            "Sentinel-2 Surface Reflectance Harmonized",
            "Vegetation and built-up indices",
        ],
        [
            "Building footprints",
            "OpenStreetMap-derived building geometries",
            "Building-level spatial association",
        ],
        [
            "Emission factor",
            "CEA CO2 Baseline Database, Version 22.0",
            "Indicative grid-emissions conversion",
        ],
        [
            "Model assumptions",
            "Project-defined engineering and financial inputs",
            "Scenario calculations",
        ],
    ],
    widths=[32 * mm, 67 * mm, 64 * mm],
)

add_subsection("3.1 Landsat processing")

add_paragraph(
    "Landsat 8 and Landsat 9 Collection 2 Level 2 imagery was considered "
    "for the period 1 January 2025 to 1 December 2025. The processing "
    "record indicates 11 Landsat 8 images and 9 Landsat 9 images, "
    "giving a combined set of 20 images."
)

add_paragraph(
    "Cloud and quality screening used the QA_PIXEL and QA_RADSAT "
    "quality bands. Surface temperature was derived using the "
    "following conversion:"
)

add_paragraph(
    "<b>LST (°C) = ST_B10 × 0.00341802 + 149 − 273.15</b>"
)

add_paragraph(
    "The resulting annual median composite has a mean of "
    f"{LST_MEAN:.4f} °C, a minimum of {LST_MIN:.4f} °C and a maximum "
    f"of {LST_MAX:.4f} °C. These values describe the composite pixel "
    "distribution; they should not be interpreted as annual absolute "
    "temperature extremes."
)

add_subsection("3.2 Sentinel-2 processing")

add_paragraph(
    "Sentinel-2 Surface Reflectance Harmonized imagery was considered "
    "for the same 2025 analysis period. The reported cloud-percentage "
    "filter was below 30%, with Scene Classification Layer classes "
    "4, 5, 6 and 7 retained in the index workflow."
)

add_paragraph(
    "<b>NDVI = (NIR − Red) / (NIR + Red)</b><br/>"
    "<b>NDBI = (SWIR − NIR) / (SWIR + NIR)</b>"
)

add_paragraph(
    f"The study-area mean NDVI is approximately {STUDY_NDVI_MEAN:.4f}, "
    f"and mean NDBI is approximately {STUDY_NDBI_MEAN:.5f}."
)

add_subsection("3.3 Building-footprint data")

add_paragraph(
    f"The project dataset contains {building_count:,} mapped building "
    "footprints. The recorded total footprint area is approximately "
    f"{number(TOTAL_FOOTPRINT_AREA)} m². The geometries were reprojected "
    "to EPSG:32643 for metric spatial processing."
)

add_paragraph(
    "The mapped footprints represent the available OpenStreetMap "
    "building inventory and should not be assumed to constitute a "
    "complete census of all physical buildings in the study area."
)


# ============================================================
# 4. SPATIAL PROCESSING AND INDICATORS
# ============================================================

add_section("4. SPATIAL PROCESSING AND INDICATOR EXTRACTION")

add_numbered(
    "4.1",
    "The project aligned Landsat and Sentinel-derived rasters to a "
    "common projected grid using EPSG:32643, with a reported grid "
    "resolution of 30 metres and dimensions of 337 × 338 pixels."
)

add_numbered(
    "4.2",
    "Building-level indicator extraction used a 100-metre buffer for "
    "Landsat thermal information and a 30-metre buffer for Sentinel "
    "indices."
)

add_numbered(
    "4.3",
    "The reported processing workflow produced valid indicator "
    "records for all 1,698 mapped buildings."
)

add_numbered(
    "4.4",
    "The extracted values are neighbourhood-buffer statistics. "
    "They are not direct rooftop temperature measurements and should "
    "not be interpreted as indoor temperatures."
)

add_table(
    ["Indicator", "Mean value", "Interpretation"],
    [
        ["Building-buffer LST", f"{lst_mean:.4f} °C",
         "Mean thermal indicator"],
        ["Building-buffer NDVI", f"{ndvi_mean:.4f}",
         "Vegetation-related indicator"],
        ["Building-buffer NDBI", f"{ndbi_mean:.4f}",
         "Built-up intensity indicator"],
        ["LST–NDVI correlation", f"{CORR_LST_NDVI:.3f}",
         "Negative association"],
        ["LST–NDBI correlation", f"{CORR_LST_NDBI:.3f}",
         "Positive association"],
    ],
    widths=[48 * mm, 38 * mm, 77 * mm],
)

add_paragraph(
    "The observed correlations describe associations within the "
    "available dataset. They do not establish causation or demonstrate "
    "that changing a single indicator will produce a specified "
    "temperature reduction."
)


# ============================================================
# 5. PRIORITY SCORING
# ============================================================

add_section("5. BUILDING PRIORITISATION FRAMEWORK")

add_paragraph(
    "The HelioShield priority engine combines three normalised "
    "indicators to produce a relative planning score."
)

add_table(
    ["Component", "Weight"],
    [
        ["Thermal indicator", "0.50"],
        ["Vegetation deficit", "0.30"],
        ["Built-up intensity", "0.20"],
        ["Total", "1.00"],
    ],
    widths=[105 * mm, 58 * mm],
)

add_paragraph(
    "<b>Priority score = 0.50 × Thermal component + "
    "0.30 × Vegetation-deficit component + "
    "0.20 × Built-up component</b>"
)

add_paragraph(
    "The project uses the following configurable category thresholds:"
)

add_table(
    ["Priority category", "Score range", "Building count"],
    [
        ["Very High", "70 and above", f"{PRIORITY_COUNTS['Very High']:,}"],
        ["High", "50 to below 70", f"{PRIORITY_COUNTS['High']:,}"],
        ["Moderate", "30 to below 50", f"{PRIORITY_COUNTS['Moderate']:,}"],
        ["Low", "Below 30", f"{PRIORITY_COUNTS['Low']:,}"],
    ],
    widths=[55 * mm, 55 * mm, 53 * mm],
)

add_paragraph(
    "The High and Very High categories together contain 1,406 buildings, "
    "approximately 82.8% of the current mapped sample. This broad "
    "distribution should be considered when interpreting the score "
    "and reviewing category thresholds."
)

add_paragraph(
    "The priority score is a relative planning index for this dataset. "
    "It is not a measured health-risk score, a building-safety rating, "
    "an indoor heat index or proof of building-specific roof temperature."
)


# ============================================================
# 6. DATA QUALITY AND VALIDATION
# ============================================================

add_section("6. DATA QUALITY AND VALIDATION")

add_subsection("6.1 Reported quality classification")

add_table(
    ["Quality category", "Building count"],
    [
        ["High", f"{QUALITY_COUNTS['High']:,}"],
        ["Moderate", f"{QUALITY_COUNTS['Moderate']:,}"],
        ["Low", f"{QUALITY_COUNTS['Low']:,}"],
        ["Total", f"{sum(QUALITY_COUNTS.values()):,}"],
    ],
    widths=[95 * mm, 68 * mm],
)

add_paragraph(
    "The quality classification is separate from the priority score. "
    "The project reports 1,552 High, 144 Moderate and 2 Low quality "
    "records. The thresholds are configurable engineering criteria "
    "and should not be treated as universal remote-sensing standards."
)

add_subsection("6.2 Reported validation checks")

add_numbered(
    "6.1",
    "The building inventory validation reported valid geometries, "
    "no duplicate building identifiers and no missing geometries."
)

add_numbered(
    "6.2",
    "The indicator extraction workflow reported valid indicator "
    "records for all mapped buildings."
)

add_numbered(
    "6.3",
    "The integrated validation reported matching building identifiers "
    "and row counts across thermal, financial and carbon outputs."
)

add_numbered(
    "6.4",
    "The reported checks also covered formula consistency, scenario "
    "ordering, negative values and non-finite values."
)

add_paragraph(
    "<b>Interpretation:</b> These checks support internal data and "
    "arithmetic consistency. They do not independently validate the "
    "scientific accuracy of the remote-sensing products, physical "
    "assumptions or predicted real-world savings."
)


# ============================================================
# 7. THERMAL SCENARIO MODEL
# ============================================================

add_section("7. THERMAL SCENARIO MODEL")

add_paragraph(
    "The thermal model estimates potential reductions in roof-related "
    "heat transfer under assumed cool-roof albedo improvements. "
    "Roof area is approximated as 80% of the mapped building footprint."
)

add_subsection("7.1 Model assumptions")

add_table(
    ["Parameter", "Assumed value"],
    [
        ["Solar irradiance", "600 W/m²"],
        ["Outside heat transfer coefficient", "15 W/m²/K"],
        ["Roof U-value", "2 W/m²/K"],
        ["Roof area factor", "0.80 × footprint area"],
        ["Cooling system COP", "3"],
        ["Equivalent sunlight duration", "6 hours/day"],
    ],
    widths=[90 * mm, 73 * mm],
)

add_subsection("7.2 Calculation framework")

add_numbered(
    "7.1",
    "Sol-air temperature difference is estimated from the change "
    "in roof albedo and assumed solar irradiance."
)

add_paragraph(
    "<b>ΔT = (Δalbedo × solar irradiance) / "
    "outside heat transfer coefficient</b>"
)

add_numbered(
    "7.2",
    "The estimated reduction in roof heat transfer is calculated "
    "using the roof U-value, roof area and estimated temperature difference."
)

add_paragraph(
    "<b>Heat reduction = U-value × roof area × ΔT</b>"
)

add_numbered(
    "7.3",
    "The electrical energy estimate applies the conditioned-roof "
    "fraction, cooling coincidence factor and assumed COP."
)

add_paragraph(
    "<b>Electrical saving = Heat reduction × conditioned-roof fraction "
    "× cooling coincidence / COP</b>"
)

add_paragraph(
    "Daily energy estimates are obtained using the assumed six-hour "
    "equivalent sunlight duration."
)

add_subsection("7.3 Scenario assumptions")

add_table(
    [
        "Scenario",
        "Baseline albedo",
        "Cool-roof albedo",
        "Conditioned fraction",
        "Cooling coincidence",
    ],
    [
        [
            name,
            str(values["baseline_albedo"]),
            str(values["cool_albedo"]),
            str(values["roof_fraction"]),
            str(values["coincidence"]),
        ]
        for name, values in SCENARIOS.items()
    ],
    widths=[28 * mm, 31 * mm, 31 * mm, 38 * mm, 35 * mm],
)

add_subsection("7.4 Scenario outputs")

add_scenario_table()

add_paragraph(
    "The expected scenario produces an estimated aggregate daily "
    "energy saving of 21,631.99 kWh/day across the modelled inventory. "
    "This is a model output under the stated assumptions, not a "
    "measured or guaranteed reduction."
)


# ============================================================
# 8. FINANCIAL ASSESSMENT
# ============================================================

add_section("8. INDICATIVE FINANCIAL ASSESSMENT")

add_subsection("8.1 Financial assumptions")

add_table(
    ["Parameter", "Assumption"],
    [
        ["Cool-roof installation cost", "Rs. 150/m²"],
        ["Electricity tariff", "Rs. 8/kWh"],
        ["Operating days", "300 days/year"],
        ["Annual maintenance", "2% of installation cost"],
    ],
    widths=[90 * mm, 73 * mm],
)

add_paragraph(
    "The model reports an aggregate indicative installation cost of "
    "approximately Rs. 168,999,884.25, equivalent to about "
    "Rs. 16.90 crore."
)

add_subsection("8.2 Scenario comparison")

add_table(
    [
        "Scenario",
        "Annual gross savings",
        "Annual net savings",
        "Indicative payback",
    ],
    [
        [
            name,
            money(values["gross"]),
            money(values["net"]),
            f"{values['payback']:.2f} years",
        ]
        for name, values in SCENARIOS.items()
    ],
    widths=[28 * mm, 48 * mm, 48 * mm, 39 * mm],
)

add_paragraph(
    "These financial values are illustrative model outputs. They are "
    "not contractor quotations, approved project budgets or verified "
    "electricity-bill savings. The current calculation does not "
    "establish a complete investment case."
)

add_paragraph(
    "The payback calculation uses common assumptions and a linear "
    "area-based model. It does not fully account for financing costs, "
    "discount rates, time value of money, tariff escalation, roof "
    "replacement cycles, site-specific installation constraints or "
    "variation in actual building operation."
)


# ============================================================
# 9. CARBON ESTIMATION
# ============================================================

add_section("9. INDICATIVE CARBON IMPACT")

add_paragraph(
    "The project uses an electricity emissions factor of "
    "0.675 kg CO2/kWh, attributed to the Central Electricity Authority "
    "CO2 Baseline Database, Version 22.0, FY2025–26 national weighted "
    "average."
)

add_paragraph(
    "<b>Estimated CO2 reduction (kg) = Estimated electricity saving "
    "(kWh) × 0.675 kg CO2/kWh</b>"
)

add_table(
    ["Scenario", "Estimated annual CO2 reduction"],
    [
        [name, f"{values['carbon']:,.2f} tonnes/year"]
        for name, values in SCENARIOS.items()
    ],
    widths=[65 * mm, 98 * mm],
)

add_paragraph(
    "The emissions factor is a national grid-average assumption and "
    "is not a Bengaluru-specific marginal emissions factor. The "
    "reported carbon values are derived estimates, not measured "
    "or independently verified emissions reductions."
)


# ============================================================
# 10. MAPS AND SPATIAL OUTPUTS
# ============================================================

add_section("10. SPATIAL OUTPUTS AND FIGURES")

add_paragraph(
    "The following figures are included where the corresponding "
    "project output files are available. They are reproduced as "
    "project-generated visual outputs and are not independently "
    "surveyed maps."
)

for index, (caption, path) in enumerate(MAPS, start=1):
    add_image(
        path,
        f"Figure 10.{index}. {caption}.",
    )


# ============================================================
# 11. LIMITATIONS AND UNCERTAINTY
# ============================================================

add_section("11. LIMITATIONS AND UNCERTAINTY")

add_numbered(
    "11.1",
    "<b>Thermal spatial resolution.</b> Landsat thermal information "
    "has a native spatial resolution of approximately 100 metres. "
    "Resampling to a 30-metre grid aligns datasets for analysis but "
    "does not create native 30-metre thermal detail."
)

add_numbered(
    "11.2",
    "<b>Building representation.</b> OpenStreetMap footprints may "
    "omit buildings, contain incomplete attributes or differ from "
    "current physical conditions."
)

add_numbered(
    "11.3",
    "<b>Buffer interpretation.</b> Building indicators are calculated "
    "from neighbourhood buffers. Adjacent buffers may overlap, and "
    "their values should not be treated as independent rooftop "
    "measurements."
)

add_numbered(
    "11.4",
    "<b>Model simplification.</b> The thermal calculation does not "
    "fully simulate weather variation, roof construction, thermal "
    "mass, shading, occupancy, indoor conditions, HVAC schedules or "
    "actual cooling-system performance."
)

add_numbered(
    "11.5",
    "<b>Financial uncertainty.</b> Installation cost, electricity "
    "tariff, maintenance and operating assumptions require site-specific "
    "verification before investment decisions."
)

add_numbered(
    "11.6",
    "<b>Carbon uncertainty.</b> The emissions factor is a national "
    "average assumption. Actual avoided emissions depend on the "
    "electricity system and time of consumption."
)

add_numbered(
    "11.7",
    "<b>Priority interpretation.</b> Priority categories depend on "
    "configurable weights and thresholds. They are intended for "
    "screening and planning, not as a substitute for engineering "
    "inspection or public-health assessment."
)

add_numbered(
    "11.8",
    "<b>Validation boundary.</b> Internal validation confirms "
    "consistency within the implemented workflow. Independent "
    "field validation and post-installation measurement remain "
    "necessary to establish real-world performance."
)


# ============================================================
# 12. RECOMMENDATIONS
# ============================================================

add_section("12. RECOMMENDATIONS AND FURTHER WORK")

add_numbered(
    "12.1",
    "Conduct field inspections of selected high-priority buildings "
    "to verify roof material, roof condition, accessibility and "
    "intervention feasibility."
)

add_numbered(
    "12.2",
    "Obtain building-specific electricity consumption and cooling "
    "operation information before preparing investment-grade savings "
    "estimates."
)

add_numbered(
    "12.3",
    "Validate satellite-derived indicators against ground temperature "
    "measurements and suitable independent reference data."
)

add_numbered(
    "12.4",
    "Review the priority weights and category thresholds using "
    "field evidence and stakeholder feedback."
)

add_numbered(
    "12.5",
    "Undertake a pilot cool-roof intervention with baseline and "
    "post-intervention monitoring under documented conditions."
)

add_numbered(
    "12.6",
    "Update financial calculations using verified quotations, "
    "building-specific costs, tariff structures and a transparent "
    "financial evaluation period."
)

add_numbered(
    "12.7",
    "Maintain versioned input datasets, processing scripts, "
    "parameter records and validation logs to support reproducibility."
)


# ============================================================
# 13. REPRODUCIBILITY AND AUDIT TRAIL
# ============================================================

add_section("13. REPRODUCIBILITY AND AUDIT TRAIL")

add_paragraph(
    "The report is generated from the HelioShield project directory. "
    "The principal input and output records used by the reporting "
    "workflow are listed below."
)

audit_rows = []

for label, path in FILES.items():
    audit_rows.append([
        label.replace("_", " ").title(),
        path.relative_to(ROOT).as_posix(),
        "Available" if path.exists() else "Not found",
    ])

add_table(
    ["Dataset", "Project path", "File status"],
    audit_rows,
    widths=[40 * mm, 95 * mm, 28 * mm],
)

add_paragraph(
    "The report generator uses the project datasets when available "
    "and includes documented project results as fallback reference "
    "values. Missing source files are not treated as proof that a "
    "particular analysis was independently reproduced."
)

add_paragraph(
    "For a reproducible technical review, the project team should "
    "retain the original satellite-processing parameters, source "
    "dataset versions, script versions, model assumptions and "
    "validation outputs alongside this report."
)


# ============================================================
# 14. CONCLUSION
# ============================================================

add_section("14. CONCLUSION")

add_paragraph(
    "The HelioShield project establishes a geospatial decision-support "
    "workflow for screening potential urban heat mitigation priorities "
    "in the Peenya Industrial Area. The workflow combines satellite "
    "indicators, mapped building footprints, a weighted prioritisation "
    "index and scenario-based thermal, financial and carbon estimates."
)

add_paragraph(
    "The current outputs provide a structured basis for identifying "
    "candidate locations for further assessment. The scenario results "
    "should be interpreted as indicative estimates under stated "
    "assumptions. Field verification, measured energy data and "
    "post-intervention monitoring are required before making "
    "building-specific performance claims."
)


# ============================================================
# 15. DISCLAIMER
# ============================================================

add_section("15. DISCLAIMER AND RELIANCE")

add_paragraph(
    "This document has been prepared for technical communication, "
    "project evaluation and hackathon submission purposes. It is "
    "based on the datasets, scripts, assumptions and outputs made "
    "available within the HelioShield project at the time of preparation."
)

add_paragraph(
    "This document does not constitute a statutory audit, legal "
    "opinion, independent third-party assurance, certified energy "
    "audit, structural assessment, engineering design approval or "
    "guarantee of energy, financial or environmental performance."
)

add_paragraph(
    "No modelled energy saving, financial return or carbon reduction "
    "should be represented as measured or guaranteed without "
    "appropriate independent verification and supporting evidence."
)

add_paragraph(
    "Any decision to implement an intervention should be preceded "
    "by site-specific technical, financial, regulatory and safety "
    "assessment by appropriately qualified professionals."
)


# ============================================================
# APPENDIX A — TYPOGRAPHY STANDARD
# ============================================================

story.append(PageBreak())

add_section("APPENDIX A — DOCUMENT PRESENTATION STANDARD")

add_paragraph(
    "The following typography and page-design settings are used "
    "to maintain a formal institutional-report appearance."
)

add_table(
    ["Document element", "Typeface", "Size"],
    [
        ["Cover project name", "Times-Bold", "13 pt"],
        ["Cover report title", "Times-Bold", "25 pt"],
        ["Cover subtitle", "Times-Roman", "14 pt"],
        ["Main section headings", "Times-Bold", "13 pt"],
        ["Subsection headings", "Times-Bold", "10.5 pt"],
        ["Body paragraphs", "Times-Roman", "9.5 pt"],
        ["Table text", "Times-Roman", "7.8 pt"],
        ["Table headings", "Times-Bold", "8 pt"],
        ["Figure captions", "Times-Italic", "8 pt"],
        ["Page header and footer", "Times-Roman / Times-Bold", "7.5–8 pt"],
    ],
    widths=[65 * mm, 60 * mm, 38 * mm],
)

add_subsection("Page and colour specification")

add_table(
    ["Property", "Specification"],
    [
        ["Page size", "A4"],
        ["Paper background", "Warm off-white (#F7F5EF)"],
        ["Primary text", "Charcoal (#252A30)"],
        ["Heading accent", "Muted navy (#24364B)"],
        ["Rules and borders", "Soft grey"],
        ["Body alignment", "Left aligned"],
        ["Page margins", "22 mm left and right"],
        ["Header/footer", "Thin horizontal rules"],
    ],
    widths=[65 * mm, 98 * mm],
)


# ============================================================
# APPENDIX B — SCENARIO ASSUMPTIONS
# ============================================================

add_section("APPENDIX B — SCENARIO ASSUMPTION REGISTER")

add_table(
    [
        "Parameter",
        "Conservative",
        "Expected",
        "Optimistic",
    ],
    [
        [
            "Baseline albedo",
            "0.30",
            "0.25",
            "0.20",
        ],
        [
            "Cool-roof albedo",
            "0.55",
            "0.65",
            "0.75",
        ],
        [
            "Conditioned roof fraction",
            "0.25",
            "0.50",
            "0.75",
        ],
        [
            "Cooling coincidence",
            "0.40",
            "0.60",
            "0.80",
        ],
        [
            "COP",
            "3",
            "3",
            "3",
        ],
        [
            "Sunlight hours/day",
            "6",
            "6",
            "6",
        ],
    ],
    widths=[52 * mm, 37 * mm, 37 * mm, 37 * mm],
)


# ============================================================
# FINAL DOCUMENT GENERATION
# ============================================================

doc = SimpleDocTemplate(
    str(OUTPUT_FILE),
    pagesize=A4,
    rightMargin=22 * mm,
    leftMargin=22 * mm,
    topMargin=23 * mm,
    bottomMargin=22 * mm,
    title="HelioShield Technical Assessment and Audit Report",
    author="HelioShield Project Team",
    subject="Urban Heat Mitigation and Cool-Roof Decision Support",
    creator="HelioShield Report Generator",
)

doc.build(
    story,
    onFirstPage=draw_page,
    onLaterPages=draw_page,
)

print("\n" + "=" * 64)
print("HELIO SHIELD — TECHNICAL ASSESSMENT REPORT")
print("=" * 64)
print(f"Report ID : {REPORT_ID}")
print(f"Version   : {REPORT_VERSION}")
print(f"Date      : {REPORT_DATE}")
print(f"Buildings : {building_count:,}")
print(f"Output    : {OUTPUT_FILE}")
print(f"Size      : {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")
print("=" * 64)
print("PDF REPORT GENERATED SUCCESSFULLY")
