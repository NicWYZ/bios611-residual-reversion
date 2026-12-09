"""Stage 3: the books of the two trading rules.

Reads the panel and the signals and writes ``data/derived/book.npz``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from residarb.config import load_config
from residarb.pipeline import book_stage, load_study, save_books

DERIVED = Path("data/derived")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    cfg = load_config(parser.parse_args().config)
    study = book_stage(load_study(DERIVED), cfg)
    save_books(study, DERIVED)
    for rule, book in (study.books or {}).items():
        print(f"{rule}: {int((abs(book.weights).sum(axis=1) > 0).sum()):,} days with a book")


if __name__ == "__main__":
    main()
