"""Every cell of the tables of the article, against the stored results.

The expected values are transcribed from the printed tables. A stored value has
to lie within half a unit of the last printed digit. Only `results/` is read.
"""
from decimal import Decimal

import pytest

from vqaudit import article_tables as tables


def agrees(value, printed: str) -> bool:
    digits = Decimal(printed)
    half_unit = 0.5 * 10.0 ** digits.as_tuple().exponent
    return abs(float(value) - float(digits)) <= half_unit * (1 + 1e-9)


def check(frame, printed: str):
    """Compare a frame with the printed rows, in order; `-` skips a cell."""
    rows = [line.split() for line in printed.strip().splitlines()]
    assert len(rows) == len(frame)
    for (label, values), cells in zip(frame.iterrows(), rows):
        assert len(cells) == len(values), label
        for column, value, cell in zip(frame.columns, values, cells):
            if cell != "-":
                assert agrees(value, cell), f"{label}, {column}: {value} against {cell}"


def test_table_1_backtest_rows():
    check(tables.table_1(), """
        4.3e-8
        2.8e-9""")


def test_table_2():
    check(tables.table_2(), """
        5.41e-1 5.41e-1 5.42e-1
        1.95e-1 1.94e-1 1.95e-1
        5.18e-2 5.15e-2 5.21e-2
        1.08e-2 1.07e-2 1.10e-2
        1.86e-3 1.80e-3 1.92e-3
        2.94e-4 2.71e-4 3.18e-4
        3.50e-5 2.77e-5 4.42e-5
        3.5e-6 1.7e-6 7.2e-6
        0 0 1.9e-6
        0 0 1.9e-6
        0 0 1.9e-6""")


def test_table_3():
    check(tables.table_3(), """
        27.3 4.55 3.31
        14.8 1.32 3.29
        3.45 1.94 6.98""")
    assert agrees(tables.table_3_caption(), "2.43")


def test_table_4():
    check(tables.table_4(), """
        0.8333 0.7791 0.0494 0.86 200
        0.6382 0.5135 0.0257 1.00 200
        1.2526 1.2504 0.0962 0.52 200""")


def test_table_5():
    check(tables.table_5(), """
        -0.9298 -0.9458 -0.7963
        -0.9495 -0.9486 -0.9010
        -0.9495 -0.9494 -0.9397""")


def test_table_6():
    frame = tables.table_6()
    assert list(frame.index) == ["adam", "nelder_mead", "spsa", "randn", "small", "uniform"]
    check(frame, """
        -0.9495 -0.9494 -0.9397
        -0.9495 -0.9468 -0.9251
        -0.9494 -0.8730 -0.7954
        -0.9495 -0.9494 -0.9397
        -0.9495 -0.9494 -0.8815
        -0.9495 -0.9494 -0.9251""")


def test_table_7():
    check(tables.table_7(), """
        -0.9495 -0.8829 37 47 58
        -0.9494 -0.7821 9 26 41
        -0.9397 -0.7727 0 1 10""")


def test_table_8():
    check(tables.table_8(), """
        0.591 0.8333 0.132
        0.608 0.8352 0.130
        0.624 0.8285 0.122
        0.654 0.8166 0.113
        0.719 0.8123 0.088
        0.793 0.8161 0.055
        0.872 0.8002 0.036
        0.954 0.7688 0.024
        1.000 0.7489 0.024""")


def test_table_9():
    check(tables.table_9(), """
        0.943 0.072 0.968 0.075
        0.950 0.042 0.979 0.045
        0.952 0.030 0.983 0.032
        0.953 0.026 0.985 0.028
        0.954 0.024 0.986 0.026
        1.000 0.024 1.000 0.025""")


def test_table_10():
    frame = tables.table_10()
    assert list(frame.index) == [4, 8, 12, 16, 20, 24, 28, 32]
    check(frame, """
        0.475 0.649 0.534 0.737 0.744 -0.088
        0.619 0.587 0.519 0.749 0.782 -0.162
        0.640 0.586 0.516 0.769 0.786 -0.182
        0.615 0.548 0.500 0.797 0.797 -0.249
        0.638 0.550 0.479 0.795 0.795 -0.245
        0.685 0.506 0.467 0.815 0.815 -0.309
        0.676 0.536 0.479 0.830 0.830 -0.294
        0.728 0.548 0.487 0.829 0.829 -0.281""")


def test_table_11():
    frame = tables.table_11()
    assert list(frame["classical_arm"]) == ["min_variance"] * 3 + ["risk_parity"] * 2
    check(frame, """
        84 -0.11 0.19 0.073 0.086 - -0.38 0.1233 0.1226 0 0
        84 -0.14 -0.01 0.174 0.162 - -0.79 0.0140 0.0140 0 0
        84 0.05 0.17 0.147 0.160 - -0.77 0.0213 0.0213 0 0
        252 0.05 0.10 0.116 0.124 - 0.05 0.0027 0.0027 1 1
        240 0.01 0.16 0.008 0.011 - 0.04 0.0067 0.0067 0 0""")


def test_table_12():
    check(tables.table_12(), """
        6 0
        0 34""")


def test_table_13():
    check(tables.table_13(), """
        6 34 0.0030 0.023
        37 3 0.019 0.031
        0 40 0.169 0.391""")


def test_order_invariance_error():
    frame = tables._csv("order_invariance_sector.csv").set_index(["arm", "orders"])
    assert agrees(frame.loc[("audited", 1), "l1_error"], "0.7032")


def test_the_comparison_rejects_a_wrong_digit():
    assert agrees(0.7032, "0.703")
    assert not agrees(0.7032, "0.704")


@pytest.mark.parametrize("number", sorted(tables.TABLES))
def test_every_table_has_a_description(number):
    assert tables.TABLES[number].__doc__
