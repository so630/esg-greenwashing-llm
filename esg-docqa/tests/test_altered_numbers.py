import random
from decimal import Decimal

import pytest

from sft.altered_numbers import alter, clean_label, company_name, lower_first, point, series

CELL = {"row_idx": 1, "gaap_tag": "us-gaap:Revenues", "unit": "USD", "ix_scale": 6, "dimensions_json": "[]",
        "gaap_label": "Revenue", "row_label": "Product revenue (1)", "period_type": "duration", "cell_id": "c"}


def cell(year, value, **more):
    return {**CELL, "col_header": f"Years Ended > December 31,{year}", "raw_display_text": value,
            "start_date": f"{year}-01-01", "end_date": f"{year}-12-31", **more}


def test_series_reads_periods_and_drops_ambiguous_rows():
    cells = [cell(2024, "1,200"), cell(2025, "1,500")]
    text = "| Product revenue (1) | $ | 1,500 | $ | 1,200 |"
    [row] = series(cells, text)
    assert row["label"] == "Product revenue" and [p["value"] for p in row["points"]] == [1500.0, 1200.0]
    assert series(cells, text + "\n| Product revenue | 9 | 8 |") == []        # the label is on two rows
    assert series([*cells, cell(2025, "700")], text) == []                    # two figures for one period


def test_point_rejects_header_and_tag_that_disagree():
    assert point(cell(2025, "5"))["when"] == "2025"
    assert point(cell(2025, "5", start_date="2024-01-01", end_date="2024-12-31")) is None
    assert point(cell(2025, "5", start_date="2025-10-01")) is None            # a quarter, not the year


@pytest.mark.parametrize("seed", range(50))
def test_near_miss_changes_the_figure_by_at_most_half_a_percent_or_one_digit(seed):
    x = alter(random.Random(seed), "near", Decimal("77.93"), 2, {"type": "%"}, {})
    assert x != Decimal("77.93") and abs(x - Decimal("77.93")) <= Decimal("0.39")


def test_names():
    assert clean_label("Total net sales (2):") == "Total net sales"
    assert lower_first("Net income") == "net income" and lower_first("United States") == "United States"
    assert company_name("TJX COMPANIES INC /DE/") == "TJX Companies"
