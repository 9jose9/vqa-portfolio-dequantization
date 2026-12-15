"""Print the thirteen tables of the article from results/.

It only reads results/; it launches no experiment, needs no price data and
writes nothing. The values are printed with more digits than the article, so
that its rounding can be checked.

Usage: python scripts/report_tables.py [--tables 5 11]
"""
from __future__ import annotations

import argparse

from vqaudit.article_tables import TABLES, table_3_caption


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", nargs="+", type=int, choices=sorted(TABLES), default=sorted(TABLES))
    args = ap.parse_args()
    for number in args.tables:
        build = TABLES[number]
        print(f"TABLE {number}. {build.__doc__}")
        print(build().to_string(float_format=lambda v: f"{v:.6g}"))
        if number == 1:
            print("The other rows are assertions of the test suite (see REPRODUCE.md).")
        if number == 3:
            print(f"caption, 15-asset method difference over 2018-2024: {table_3_caption():.6g}")
        print()


if __name__ == "__main__":
    main()
