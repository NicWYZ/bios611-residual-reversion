"""Download membership, sectors and prices, and build the daily universe."""

import argparse
import sys
from pathlib import Path

from residarb.config import load_config
from residarb.coursedata import DataCheckError, run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    args = parser.parse_args()
    try:
        summary = run(load_config(args.config), Path("results/data.json"))
    except DataCheckError as error:
        print(f"make_data: data check failed: {error}", file=sys.stderr)
        return 1
    print(f"make_data: {summary['rows']:,} rows, {summary['trading_days']:,} trading days")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
