"""The three stages (residual panel, signals, books) and their files under ``data/derived/``.

Every array has days on its first axis, and row t depends on data through day t only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd

from residarb.book import Book, build_books
from residarb.config import StudyConfig
from residarb.data.clean import align_to_calendar, to_wide, trading_calendar
from residarb.data.universe import sp500_universe_table
from residarb.factors import CLIP, FactorPanel, residual_panel
from residarb.ou import SignalPanel, signal_panel

__all__ = [
    "BOOK_FILE",
    "PANEL_FILE",
    "SIGNAL_FILE",
    "Study",
    "book_stage",
    "load_study",
    "panel_stage",
    "save_books",
    "save_panel",
    "signal_stage",
]

PANEL_FILE = "panel.npz"
SIGNAL_FILE = "signals.npz"
BOOK_FILE = "book.npz"
_FACTOR_FILE = "factors.npz"


@dataclass(frozen=True)
class Study:
    dates: pd.DatetimeIndex
    ids: pd.Index
    ret: np.ndarray  # T x N, as recorded (not clipped)
    universe: np.ndarray
    factors: FactorPanel
    signals: SignalPanel | None = None
    books: dict[str, Book] | None = None


def panel_stage(
    rows: pd.DataFrame, membership: pd.DataFrame, cfg: StudyConfig, clip: float = CLIP
) -> Study:
    calendar = trading_calendar(rows)
    rows = align_to_calendar(rows, calendar)
    table = sp500_universe_table(rows, membership, cfg.universe)
    ret = to_wide(rows, "ret").reindex(index=table.index, columns=table.columns)
    factors = residual_panel(ret, table, cfg.factors, clip=clip)
    return Study(
        dates=factors.dates,
        ids=factors.ids,
        ret=ret.to_numpy(dtype="float64"),
        universe=table.to_numpy(dtype=bool),
        factors=factors,
    )


def signal_stage(study: Study, cfg: StudyConfig) -> Study:
    signals = signal_panel(
        study.factors.resid, study.universe, study.dates, study.ids, cfg.signal.L
    )
    return replace(study, signals=signals)


def book_stage(study: Study, cfg: StudyConfig) -> Study:
    if study.signals is None:
        raise ValueError("the signal stage has not run")
    return replace(study, books=build_books(study, cfg))


def save_panel(study: Study, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    study.factors.save(directory / _FACTOR_FILE)
    np.savez_compressed(directory / PANEL_FILE, ret=study.ret, universe=study.universe)


def save_books(study: Study, directory: str | Path) -> None:
    arrays = {
        f"{rule}.{f.name}": getattr(book, f.name)
        for rule, book in (study.books or {}).items()
        for f in fields(book)
    }
    np.savez_compressed(Path(directory) / BOOK_FILE, **arrays)


def load_study(directory: str | Path, *, signals: bool = True, books: bool = False) -> Study:
    directory = Path(directory)
    factors = FactorPanel.load(directory / _FACTOR_FILE)
    with np.load(directory / PANEL_FILE) as f:
        ret, universe = f["ret"], f["universe"]
    study = Study(dates=factors.dates, ids=factors.ids, ret=ret, universe=universe, factors=factors)
    if signals:
        study = replace(study, signals=SignalPanel.load(directory / SIGNAL_FILE))
    if books:
        with np.load(directory / BOOK_FILE) as f:
            rules = sorted({name.split(".", 1)[0] for name in f.files})
            loaded = {
                rule: Book(**{fl.name: f[f"{rule}.{fl.name}"] for fl in fields(Book)})
                for rule in rules
            }
        study = replace(study, books=loaded)
    return study
