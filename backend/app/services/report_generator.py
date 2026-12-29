"""Professional PDF (ReportLab) and JSON report generation for VeriScan investigations."""

from __future__ import annotations

import json
from io import BytesIO
from typing import Dict
from xml.sax.saxutils import escape

from app.models.schemas import InvestigationDetailOut

VERDICT_LABELS: Dict[str, str] = {
    "supported": "Supported",
    "refuted": "Refuted",
    "partially_supported": "Partially Supported",
    "mixed_evidence": "Mixed Evidence",
    "misleading": "Misleading",
    "outdated": "Outdated",
    "insufficient_evidence": "Insufficient Evidence",
    "not_independently_verifiable": "Not Independently Verifiable",
}


def generate_json_report(inv: InvestigationDetailOut) -> str:
    payload = {
        "report_format": "veriscan-audit-report-v1",
        "platform": "VeriScan — The independent verification layer for artificial intelligence",
        "investigation": inv.model_dump(),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _safe(text: str) -> str:
    return escape((text or "").replace("\r", " ").replace("\n", " "))


def generate_pdf_report(inv: InvestigationDetailOut) -> bytes:
    """Build a crisp, executive-grade PDF audit report using pure-Python ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"VeriScan Audit Report - {inv.title}",
        author="VeriScan Autonomous Verification Engine",
    )

    styles = getSampleStyleSheet()
    brand_style = ParagraphStyle("Brand", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=2)
    tagline_style = ParagraphStyle("Tag", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#475569"), spaceAfter=10)
    h2_style = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#0F172A"), spaceBefore=12, spaceAfter=5)
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9, leading=12.5, textColor=colors.HexColor("#1E293B"))
    muted_style = ParagraphStyle("Muted", parent=styles["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#64748B"))
    claim_style = ParagraphStyle("ClaimTitle", parent=styles["Normal"], fontSize=9.5, leading=13, textColor=colors.HexColor("#0F172A"), spaceAfter=2)

    story = []

    # Header
    story.append(Paragraph("VERISCAN AUDIT REPORT", brand_style))
    story.append(Paragraph("The independent verification layer for artificial intelligence", tagline_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#3B82F6"), spaceAfter=8))

    if inv.is_synthetic_demo:
        story.append(Paragraph("<b>NOTICE:</b> This report contains clearly labeled <b>SYNTHETIC DEMO DATA</b>.", muted_style))
        story.append(Spacer(1, 4))

    # Metadata summary table
    trust_txt = f"{inv.trust_score:.1f} / 100" if inv.trust_score is not None else "N/A (no factual claims)"
    meta_rows = [
        ["Investigation ID", _safe(inv.id), "Status", _safe(inv.status.value.replace("_", " ").title())],
        ["Engine Mode", _safe(inv.engine_mode.replace("_", " ").title()), "Trust Score", trust_txt],
        ["Total Statements", str(inv.total_claims), "Factual Claims", str(inv.factual_claims)],
        ["Citations Audited", str(len(inv.citations)), "Created (UTC)", _safe(inv.created_at[:19].replace("T", " "))],
    ]
    meta_tbl = Table(meta_rows, colWidths=[34 * mm, 55 * mm, 32 * mm, 57 * mm])
    meta_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(meta_tbl)
    story.append(Spacer(1, 8))

    # Question & AI Answer
    story.append(Paragraph("1. Question Investigated", h2_style))
    story.append(Paragraph(_safe(inv.question), body_style))

    story.append(Paragraph("2. Submitted AI-Generated Answer", h2_style))
    story.append(Paragraph(_safe(inv.ai_answer[:6000]), body_style))

    # Verdict breakdown
    story.append(Paragraph("3. Verdict Summary", h2_style))
    v_rows = [["Verdict", "Count"]]
    for vk, vc in sorted(inv.verdict_counts.items(), key=lambda x: -x[1]):
        v_rows.append([VERDICT_LABELS.get(vk, vk), str(vc)])
    if len(v_rows) == 1:
        v_rows.append(["None", "0"])
    v_tbl = Table(v_rows, colWidths=[80 * mm, 30 * mm])
    v_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("PADDING", (0, 0), (-1, -1), 4.5),
        ])
    )
    story.append(v_tbl)

    # Claims & Evidence
    story.append(Paragraph("4. Claim-Level Findings & Evidence", h2_style))
    for claim in inv.claims:
        v_label = VERDICT_LABELS.get(claim.verdict.value, claim.verdict.value)
        c_label = claim.classification.value.replace("_", " ").title()
        story.append(
            Paragraph(
                f"<b>Claim #{claim.claim_index}</b> [{_safe(c_label)}] &nbsp;&bull;&nbsp; "
                f"<b>Verdict: {_safe(v_label)}</b> (Confidence: {int(claim.confidence * 100)}%)",
                claim_style,
            )
        )
        story.append(Paragraph(f"<i>Original:</i> {_safe(claim.original_text)}", body_style))
        story.append(Paragraph(f"<i>Reasoning:</i> {_safe(claim.reasoning)}", muted_style))
        for ev in claim.evidence[:3]:
            page_ref = f" (p.{ev.page_number})" if ev.page_number else ""
            story.append(
                Paragraph(
                    f"&nbsp;&nbsp;&bull; <b>[{_safe(ev.stance.value.upper())}]</b> {_safe(ev.source_title)}{page_ref} "
                    f"(rel={ev.relevance_score:.2f}, q={ev.source_quality_score:.2f}): {_safe(ev.excerpt[:280])}",
                    muted_style,
                )
            )
        if claim.limitations:
            story.append(Paragraph(f"&nbsp;&nbsp;<i>Limitations:</i> {_safe(' '.join(claim.limitations))}", muted_style))
        story.append(Spacer(1, 5))

    # Citations
    story.append(Paragraph("5. Citation Audit", h2_style))
    if not inv.citations:
        story.append(Paragraph("No citations or source URLs were detected or supplied.", muted_style))
    else:
        c_rows = [["Citation", "Type", "Status", "HTTP", "Assessment"]]
        for cit in inv.citations[:25]:
            c_rows.append([
                Paragraph(_safe(cit.raw_text[:80]), muted_style),
                _safe(cit.citation_type),
                _safe(cit.status.value.replace("_", " ").title()),
                str(cit.http_status) if cit.http_status else "-",
                Paragraph(_safe(cit.explanation[:120]), muted_style),
            ])
        c_tbl = Table(c_rows, colWidths=[50 * mm, 22 * mm, 32 * mm, 14 * mm, 60 * mm], repeatRows=1)
        c_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ])
        )
        story.append(c_tbl)

    # Warnings & Limitations
    if inv.warnings or inv.limitations:
        story.append(Paragraph("6. Methodology Limitations & Warnings", h2_style))
        for item in inv.warnings + inv.limitations:
            story.append(Paragraph(f"&bull; {_safe(item)}", muted_style))

    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=4))
    story.append(
        Paragraph(
            "Generated by VeriScan — Evidence-first AI answer auditing. Automated verification assists human judgment "
            "and never treats absence of evidence as proof of falsehood.",
            muted_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
