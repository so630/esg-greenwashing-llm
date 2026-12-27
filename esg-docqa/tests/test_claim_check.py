import pytest

from docqa.claim_check import Calculation, equal_at_precision, grounded_in, run_checks

PARAS = {5: "Shares were redeemed at $10.32 per share", 9: "Investing activities | $ | (10,242 | ) | (20,317 | )"}


@pytest.mark.parametrize("value,cited,expected", [
    ("$10.32", 5, True),
    ("$10.32", 9, True),       # right figure, wrong paragraph id
    ("-20.317", 9, True),      # thousands copied as millions
    ("20.318", 9, False),
    ("203.17", 9, False),      # not a thousands / millions / billions shift
    ("$10.33", 5, False),
    ("Nil", 5, False),
])
def test_grounded_in(value, cited, expected):
    assert grounded_in(value, PARAS, cited) is expected


@pytest.mark.parametrize("computed,claimed,expected", [
    (77.93, "77.94%", False),
    (77.936, "77.94%", True),
    (434.0, "$434,000", True),          # the statement is in thousands
    (-434.0, "a decrease of $434,000", True),
    (0.0025, "2.5%", False),            # a percentage is never rescaled
    (68000.0, "$68 million", True),
    (69000.0, "$68 million", False),
])
def test_equal_at_precision(computed, claimed, expected):
    assert equal_at_precision(computed, claimed) is expected


def test_misquoted_claim_figure_decides_nothing():
    calc = Calculation(operands=[{"name": "a", "value": "10,242", "paragraph": 9, "quote": ""},
                                 {"name": "b", "value": "20,317", "paragraph": 9, "quote": ""}],
                       checks=[{"claimed": "98.48%", "relation": "equal", "formula": "(b - a) / a * 100"}],
                       other_assertions=False)
    assert run_checks(calc, PARAS, "It rose by 98.48%.")[0]["holds"] is False
    assert run_checks(calc, PARAS, "It rose by 98.37%.")[0]["holds"] is None


def check_one(claim, formula, claimed, a="100", b="105", names=("sales_2023", "sales_2024")):
    calc = Calculation(operands=[{"name": n, "value": v, "paragraph": 1, "quote": ""} for n, v in zip(names, (a, b))],
                       checks=[{"claimed": claimed, "relation": "equal", "formula": formula}], other_assertions=False)
    return run_checks(calc, {1: f"| Sales | {a} | {b} |"}, claim)[0]["holds"]


@pytest.mark.parametrize("formula", ["(sales_2024 - sales_2023) / sales_2023 * 100",
                                     "(sales_2023 - sales_2024) / sales_2023 * 100"])
def test_direction_is_read_from_the_figures(formula):
    assert check_one("Sales rose 5% from 2023 to 2024.", formula, "5%") is True
    assert check_one("Sales fell 5% from 2023 to 2024.", formula, "5%") is False
    assert check_one("The change in sales was 5%.", formula, "5%") is True                # no direction stated
    assert check_one("Sales fell 5% while costs increased.", formula, "5%") is True       # both: not decided here


def test_direction_is_left_alone_when_unclear():
    f = "(loss_2024 - loss_2023) / loss_2023 * 100"
    assert check_one("Net loss fell 5%.", f, "5%", "(100)", "(105)", ("loss_2023", "loss_2024")) is True
    assert check_one("Costs decreased the margin by 5.", "costs_2024 - sales_2024", "5", "100", "105",
                     ("sales_2024", "costs_2024")) is True


def test_formulas_python_cannot_read_as_written():
    names = ("R&D_2023", "R&D_2024")
    assert check_one("R&D rose 5%.", "(R&D_2024 - R&D_2023) / R&D_2023 * 100", "5%", names=names) is True
    assert check_one("Sales rose by 1,000.5.", "$3,611.5 - 2,611", "1,000.5", "2,611", "3,611.5") is True
    assert check_one("Sales rose 6%.", "(3,611 / 1,601 - 1) * 100", "6%", "1,601", "3,611") is False
