"""Unit tests for deterministic date, percentage, numerical, directional, and entity checks."""

from app.services.checks import run_deterministic_checks


def test_percentage_match_and_mismatch():
    checks_ok, num_ok, _ = run_deterministic_checks(
        "Solar accounted for 73% of additions in 2024.",
        "In 2024, solar photovoltaic accounted for 73% of net renewable additions.",
    )
    assert num_ok == "consistent"
    assert any(c.check_type == "percentage" and c.status == "consistent" for c in checks_ok)

    checks_bad, num_bad, _ = run_deterministic_checks(
        "Solar accounted for 95% of additions in 2024.",
        "In 2024, solar photovoltaic accounted for 73% of net renewable additions.",
    )
    assert num_bad == "mismatch"
    assert any(c.check_type == "percentage" and c.status == "mismatch" for c in checks_bad)


def test_date_discrepancy_detected():
    checks, _, temp_status = run_deterministic_checks(
        "The EU AI Act entered into force in 2021.",
        "The EU AI Act entered into force on August 1, 2024.",
    )
    assert temp_status == "mismatch"
    assert any(c.check_type == "date" and c.status == "mismatch" for c in checks)


def test_directional_contradiction_detected():
    checks, num_status, _ = run_deterministic_checks(
        "Coal generation increased sharply in 2024.",
        "Coal generation decreased by 1.1% globally in 2024.",
    )
    assert num_status == "mismatch"
    assert any(c.check_type == "comparison" and c.status == "mismatch" for c in checks)


def test_scaled_quantity_match():
    checks, num_status, _ = run_deterministic_checks(
        "Global capacity reached 3,870 GW and revenue was $2 billion.",
        "In 2024 capacity reached 3,870 GW with revenue of $2,000 million.",
    )
    assert num_status == "consistent"
    assert any(c.check_type == "number" and c.status == "consistent" for c in checks)
