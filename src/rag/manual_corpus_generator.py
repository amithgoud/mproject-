"""Generate realistic multi-page OEM Sewing Machine & Quality SOP PDFs for RAG indexing & 4-Gate verification testing.

Includes:
  1. OEM Lockstitch Machine Manual (JUKI/Brother class, needle-thread tables, tension limits, stitch diagram).
  2. Apparel Quality SOP & Defect Troubleshooting Guide (skipped stitches, open seams, fabric damage, uneven stitching).
  3. Conflicting Legacy Technical Bulletin (used specifically to validate RAG Gate 1 Pre-NLI Conflict Detection).
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing, Line, Rect, String

from src.utils.config import ROOT_DIR


def _build_stitch_diagram() -> Drawing:
    """Create a vector stitch-balance schematic (correct knot vs top-tight vs bobbin-tight)."""
    d = Drawing(440, 120)
    d.add(Rect(10, 45, 420, 30, fillColor=colors.whitesmoke, strokeColor=colors.grey))
    d.add(String(18, 92, "Lockstitch ISO 301 Thread Tension Balance Schematic", fontSize=10))
    # Upper thread wave (balanced center knot)
    for x in range(25, 405, 30):
        d.add(Line(x, 75, x + 15, 60, strokeColor=colors.navy, strokeWidth=1.8))
        d.add(Line(x + 15, 60, x + 30, 75, strokeColor=colors.navy, strokeWidth=1.8))
        d.add(Line(x, 45, x + 15, 60, strokeColor=colors.crimson, strokeWidth=1.6))
        d.add(Line(x + 15, 60, x + 30, 45, strokeColor=colors.crimson, strokeWidth=1.6))
    d.add(String(18, 20, "Target Ratio: Upper Tension ~ 3.8 x Bobbin Tension (knot centered at mid-ply)", fontSize=8))
    return d


def generate_sample_oem_manuals(out_dir: Path | None = None) -> list[Path]:
    """Write 3 structured PDF manuals into data/raw/manuals/."""
    target_dir = out_dir or (ROOT_DIR / "data" / "raw" / "manuals")
    target_dir.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    created: list[Path] = []

    # 1. OEM Lockstitch Machine Manual (2 pages with tables & diagram)
    p1 = target_dir / "OEM_Lockstitch_Manual_Rev2026.pdf"
    doc1 = SimpleDocTemplate(str(p1), pagesize=letter)
    story1 = [
        Paragraph("OEM High-Speed Lockstitch Machine Operating Manual (Rev 2026.1)", styles["Title"]),
        Spacer(1, 10),
        Paragraph("Section 1: Approved Machine Operating Limits by Fabric Category", styles["Heading2"]),
        Paragraph(
            "Operators must verify fabric GSM, weave, and stretch before setting machine speed (SPM), "
            "upper thread tension (cN), bobbin tension (cN), stitch density (SPI), and presser foot pressure (N). "
            "Never exceed fabric-specific maximum speed limits to prevent needle overheating and fabric damage.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
    ]
    limits_table = Table(
        [
            ["Fabric Profile", "Speed (SPM)", "Upper Tension (cN)", "Bobbin Tension (cN)", "SPI Range", "Foot Pressure (N)", "Allowed Needles (Nm)"],
            ["Lightweight Delicate (<140 GSM)", "1200 - 3600", "40 - 135", "12 - 35", "10 - 18", "15 - 35", "70, 80, 90 (R / SES)"],
            ["Medium Knit / Stretch (>=8%)", "1500 - 4200", "55 - 165", "15 - 42", "9 - 16", "18 - 42", "70, 80, 90 (SES / SUK only)"],
            ["Heavyweight Denim / Twill (>=260 GSM)", "1500 - 4500", "95 - 240", "22 - 65", "6 - 12", "30 - 65", "90, 100, 110"],
        ],
        repeatRows=1,
    )
    limits_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ]
        )
    )
    story1.extend([limits_table, Spacer(1, 14), _build_stitch_diagram(), Spacer(1, 12)])
    story1.append(Paragraph("Section 2: Needle Size (Nm) vs Thread Ticket (Tex) Compatibility", styles["Heading2"]))
    nt_table = Table(
        [
            ["Needle Size (Nm)", "Approved Thread Tex Range", "Recommended Needle Point", "Max Continuous Hours"],
            ["70 Nm", "18 - 30 Tex", "R_round or SES_light_ball", "8.0 hours"],
            ["80 Nm", "24 - 40 Tex", "R_round or SES_light_ball", "8.0 hours"],
            ["90 Nm", "30 - 55 Tex", "R_round / SES / SUK", "8.0 hours"],
            ["100 Nm", "40 - 75 Tex", "R_round / SUK_medium_ball", "8.0 hours"],
            ["110 Nm", "50 - 95 Tex", "R_round / LR_leather_wedge", "8.0 hours"],
        ]
    )
    nt_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E5E4E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story1.append(nt_table)
    doc1.build(story1)
    created.append(p1)

    # 2. Troubleshooting & Quality SOP PDF
    p2 = target_dir / "Apparel_Quality_SOP_Troubleshooting.pdf"
    doc2 = SimpleDocTemplate(str(p2), pagesize=letter)
    story2 = [
        Paragraph("Standard Operating Procedure: Proactive Garment Defect Prevention (SOP-QC-404)", styles["Title"]),
        Spacer(1, 10),
        Paragraph("1. Skipped Stitches Remediation", styles["Heading2"]),
        Paragraph(
            "Primary causes: worn needle (> 8.0 hours continuous use), undersized needle eye for thread Tex, "
            "using sharp R_round needles on stretch knit fabrics (>= 8% stretch) instead of SES_light_ball or SUK_medium_ball, "
            "or excessive speed above 3600 SPM on delicate fabrics. Action: inspect and replace needle at 8 hours, "
            "switch to ballpoint SES/SUK on knits, verify presser foot pressure >= 22 N, and reduce speed within OEM limits.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("2. Open Seam & Low Seam Strength Remediation", styles["Heading2"]),
        Paragraph(
            "Primary causes: excessive tension imbalance (|upper_tension - 3.8 * bobbin_tension| > 18 cN), "
            "low stitch density (SPI < 9 on medium/heavyweight woven seams), or undersized thread Tex. "
            "Action: rebalance upper and bobbin tension toward the 3.8:1 lockstitch ratio, raise SPI within the fabric profile bounds, "
            "and ensure thread Tex matches seam load.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("3. Fabric Damage & Puckering Remediation", styles["Heading2"]),
        Paragraph(
            "Primary causes: oversized needle (> 90 Nm on delicate <140 GSM fabrics), sharp R_round point severing knit yarns, "
            "excessive presser foot pressure (> 35 N on lightweight fabric), or needle overheating at high SPM. "
            "Action: downsize needle to 70 or 80 Nm, lower presser foot pressure, and reduce machine speed.",
            styles["BodyText"],
        ),
        Spacer(1, 8),
        Paragraph("4. Uneven Stitching Remediation", styles["Heading2"]),
        Paragraph(
            "Primary causes: inconsistent bobbin/upper thread feeding, insufficient presser foot feed traction (< 20 N), "
            "and high-speed ply slippage. Action: clean bobbin case, equalize tension ratio, and adjust presser foot pressure.",
            styles["BodyText"],
        ),
    ]
    doc2.build(story2)
    created.append(p2)

    # 3. Conflicting Legacy Bulletin (specifically tests Gate 1 Pre-NLI Conflict Detector)
    p3 = target_dir / "Legacy_Bulletin_1998_Superseded.pdf"
    doc3 = SimpleDocTemplate(str(p3), pagesize=letter)
    story3 = [
        Paragraph("Technical Bulletin TB-1998-02 (Superseded Draft)", styles["Title"]),
        Spacer(1, 10),
        Paragraph("Note on Lightweight Satin High-Speed Operation", styles["Heading2"]),
        Paragraph(
            "For lightweight delicate satin fabrics (<140 GSM), operators may run machine speed up to 4800 SPM "
            "with a 110 Nm needle and presser foot pressure at 55 N to maximize output.",
            styles["BodyText"],
        ),
    ]
    doc3.build(story3)
    created.append(p3)
    return created
