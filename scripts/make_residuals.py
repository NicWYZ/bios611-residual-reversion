"""Stage 1: the universe and the one-step out-of-sample residual panel.

Reads the cached price panel and the membership table that ``make data`` left, and writes
``data/derived/panel.npz``, ``factors.npz`` and ``results/panel.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from residarb.config import load_config
from residarb.data.loaders import find_cache, get_source, load_or_fetch, processed_dir
from residarb.data.universe import universe_from_long
from residarb.pipeline import panel_stage, save_panel

DERIVED = Path("data/derived")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    cfg = load_config(parser.parse_args().config)

    source = get_source(cfg)
    if find_cache(source, cfg.data.start, cfg.data.end, cfg.data.cache_dir) is None:
        raise SystemExit("no cached price panel for this config; run `make data` first")
    columns = ["date", "id", "ret", "prc", "vol", "is_delist"]
    rows = load_or_fetch(
        source, cfg.data.start, cfg.data.end, cfg.data.cache_dir, columns=columns
    ).rows
    membership = pd.read_parquet(processed_dir(cfg) / "membership.parquet")

    started = time.time()
    study = panel_stage(rows, membership, cfg)
    seconds = time.time() - started

    saved = universe_from_long(pd.read_parquet(processed_dir(cfg) / "universe.parquet"))
    saved = saved.reindex(index=study.dates, columns=study.ids, fill_value=False)
    if not np.array_equal(saved.to_numpy(dtype=bool), study.universe):
        raise SystemExit("the universe differs from data/processed/.../universe.parquet")

    save_panel(study, DERIVED)
    f = study.factors
    summary = {
        "days": len(study.dates),
        "ids": len(study.ids),
        "first_estimate": str(study.dates[np.flatnonzero(f.n_stocks)[0]].date()),
        "residuals": int(np.isfinite(f.resid).sum()),
        "seconds": round(seconds, 1),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/panel.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
