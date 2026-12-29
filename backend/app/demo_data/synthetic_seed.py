"""Clearly labeled synthetic documents & sample investigation for instant local evaluation."""

from __future__ import annotations

from app.models.schemas import InvestigationCreateRequest

SYNTHETIC_DOCUMENTS = [
    {
        "filename": "SYNTHETIC_2025_Global_Renewable_Grid_Brief.txt",
        "content": (
            "SYNTHETIC DEMO DOCUMENT — Created solely for VeriScan local verification testing.\n"
            "Not a real published report.\n\n"
            "Executive Summary (2025 Edition)\n"
            "In 2024, global renewable electricity capacity reached 3,870 GW, representing an increase of 13.8% "
            "compared to 2023. Solar photovoltaic installations accounted for 73% of all net renewable additions "
            "during 2024. Wind energy capacity expanded by 117 GW in 2024.\n\n"
            "Battery Storage & Grid Reliability\n"
            "Utility-scale battery storage deployments grew by 64% globally in 2024, with average lithium-iron-phosphate "
            "(LFP) pack costs falling to $115 per kWh by December 2024. Grid-scale batteries did NOT eliminate the need "
            "for seasonal long-duration storage in high-latitude regions.\n\n"
            "Regional Highlights\n"
            "India added 24.5 GW of solar capacity in 2024, surpassing its previous annual record. "
            "European Union wind and solar combined generated 29% of total EU electricity in 2024.\f"
            "Page 2 — Emissions and Policy Notes (SYNTHETIC DEMO DATA)\n"
            "Global power-sector carbon intensity declined by 4.2% in 2024 to 445 g CO2 per kWh. "
            "Despite record renewable additions, coal generation decreased by only 1.1% globally in 2024 due to "
            "rising electricity demand from industrial cooling and data centers.\n"
        ),
    },
    {
        "filename": "SYNTHETIC_2024_AI_Safety_Governance_Notes.txt",
        "content": (
            "SYNTHETIC DEMO DOCUMENT — Created solely for VeriScan local verification testing.\n"
            "Not a real published report.\n\n"
            "Evaluation Standards\n"
            "The NIST AI Risk Management Framework (AI RMF 1.0) was published in January 2023. "
            "The EU AI Act entered into force on August 1, 2024, with prohibitions on unacceptable-risk systems "
            "applying six months later in February 2025.\n\n"
            "Retrieval-Augmented Verification\n"
            "Benchmark studies in this synthetic brief report that hybrid retrieval combining BM25 lexical search "
            "and dense vector search reduced unsupported citation rates by 38% compared to ungrounded generation. "
            "However, semantic similarity alone does not guarantee factual entailment, because passages can share "
            "entities while reporting conflicting dates or percentages.\n"
        ),
    },
]

SYNTHETIC_INVESTIGATION = InvestigationCreateRequest(
    title="[SYNTHETIC DEMO] 2024 Renewable Energy & AI Governance Audit",
    question="How much did global renewable electricity capacity grow in 2024, and when did the EU AI Act enter into force?",
    ai_answer=(
        "In 2024, global renewable electricity capacity reached 3,870 GW, representing an increase of 13.8% compared to 2023. "
        "Solar photovoltaic installations accounted for 95% of all net renewable additions during 2024. "
        "The EU AI Act entered into force on August 1, 2024, and the NIST AI Risk Management Framework was published in January 2023. "
        "Grid-scale batteries eliminated the need for seasonal long-duration storage in high-latitude regions. "
        "In my opinion, solar power is the most inspiring technology of the century. "
        "By 2035, utility storage will completely replace all fossil peaker plants globally. "
        "Organizations should audit AI answers against primary documents before publishing them. "
        "According to SYNTHETIC_2025_Global_Renewable_Grid_Brief.txt, India added 24.5 GW of solar capacity in 2024. "
        "A detailed breakdown is available at https://example.com/2099/fake-energy-report."
    ),
    source_urls=[],
    use_library=True,
    use_web_search=False,
    check_citations=True,
    mode_preference="local",
)
