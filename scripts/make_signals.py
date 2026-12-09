"""Stage 2: every stock's signal window (the Ornstein-Uhlenbeck fit) on every day.

Reads ``data/derived/panel.npz`` and writes ``data/derived/signals.npz``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from residarb.config import load_config
from residarb.pipeline import SIGNAL_FILE, load_study, signal_stage

DERIVED = Path("data/derived")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    cfg = load_config(parser.parse_args().config)
    study = signal_stage(load_study(DERIVED, signals=False), cfg)
    assert study.signals is not None
    study.signals.save(DERIVED / SIGNAL_FILE)
    print(f"signal windows: {int(study.signals.valid.sum()):,}")


if __name__ == "__main__":
    main()
