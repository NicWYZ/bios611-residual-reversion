"""The data step: S&P 500 membership and sectors from Wikipedia, prices from Yahoo,
and the daily universe, with checks and a summary for the report."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

from residarb.config import StudyConfig
from residarb.data import universe as uni
from residarb.data.clean import align_to_calendar, trading_calendar
from residarb.data.loaders import (
    MANIFEST,
    find_cache,
    load_or_fetch,
    processed_dir,
)
from residarb.data.yahoo import YFinanceSource

# Fewer tickers than this share with any price row means a throttled pull.
MIN_TICKER_SHARE = 0.5
# The median universe size per day in every year from 2006 must lie in this range.
UNIVERSE_MEDIAN_RANGE = (300, 600)
UNIVERSE_CHECK_FROM_YEAR = 2006
# The panel must reach data.end minus this many calendar days.
STALE_DAYS = 10
REPORT_FROM = pd.Timestamp("2010-01-04")
LARGE_RETURN = 0.5
# An addition logged under a ticker nobody uses any more is linked to a current member
# whose "Date added" lies within this many calendar days of it.
RENAME_LINK_DAYS = 5
# A former member whose first price comes this many days after the sample starts is
# counted as one whose spell start is unknown.
LATE_PRICE_DAYS = 30

UNIVERSE_COLUMNS = ["date", "id", "ret", "prc", "vol", "is_delist"]


class DataCheckError(RuntimeError):
    pass


class WikipediaPages:
    """Requests each page once per run."""

    def __init__(self) -> None:
        self.requests: list[str] = []
        self._texts: dict[str, str] = {}

    def read_html(self, url: str) -> list[pd.DataFrame]:
        if url not in self._texts:
            self.requests.append(url)
            self._texts[url] = uni.http_text(url)
        return pd.read_html(StringIO(self._texts[url]))


def _members_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    return next(t for t in tables if "Symbol" in [str(c) for c in t.columns])


def parse_sectors(tables: list[pd.DataFrame]) -> pd.DataFrame:
    current = _members_table(tables)
    missing = [c for c in ("GICS Sector", "GICS Sub-Industry") if c not in current.columns]
    if missing:
        raise ValueError(f"the S&P 500 members table has no column {missing}; layout changed")
    out = pd.DataFrame(
        {
            "id": current["Symbol"].astype(str).map(uni.normalise_ticker),
            "sector": current["GICS Sector"].astype("string").str.strip(),
            "sub_industry": current["GICS Sub-Industry"].astype("string").str.strip(),
        }
    )
    out = out.loc[current["Symbol"].notna().to_numpy()]
    return out.drop_duplicates("id").sort_values("id", ignore_index=True).astype(
        {"id": str, "sector": object, "sub_industry": object}
    )


def clean_changes(changes: pd.DataFrame) -> pd.DataFrame:
    """Strip markup residue from the tickers (``"ITT |"`` and the like)."""
    out = changes.copy()
    for column in ("added", "removed"):
        out[column] = out[column].astype(str).str.replace(r"[^A-Z0-9-]", "", regex=True)
    return out


def parse_date_added(tables: list[pd.DataFrame]) -> pd.Series:
    current = _members_table(tables)
    column = next((c for c in current.columns if str(c).strip().lower() == "date added"), None)
    if column is None:
        return pd.Series(dtype="datetime64[ns]")
    known = current.loc[current["Symbol"].notna()]
    out = pd.Series(
        pd.to_datetime(known[column], errors="coerce").to_numpy(),
        index=known["Symbol"].astype(str).map(uni.normalise_ticker).to_numpy(),
    )
    return out.loc[~out.index.duplicated()]


def _unmatched_adds(current: list[str], changes: pd.DataFrame) -> list[int]:
    """Additions the backward walk of ``build_membership`` never uses."""
    open_now = {uni.normalise_ticker(t) for t in current}
    unmatched: list[int] = []
    ordered = changes.sort_values("date", ascending=False)
    for label, added, removed in zip(
        ordered.index, ordered["added"], ordered["removed"], strict=True
    ):
        if added:
            if added in open_now:
                open_now.discard(added)
            else:
                unmatched.append(label)
        if removed:
            open_now.add(removed)
    return unmatched


def link_renames(
    current: list[str], changes: pd.DataFrame, date_added: pd.Series, start: date
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Put a renamed current member's addition under today's ticker.

    The log names a stock by its ticker on the day of the change. An unmatched addition is
    linked to a current member when the member's ticker appears nowhere in the log, its
    "Date added" is within ``RENAME_LINK_DAYS`` of the addition, and the pairing is one to
    one. A link can only shorten a member's spell, never lengthen it.
    """
    out = changes.copy()
    members = sorted({uni.normalise_ticker(t) for t in current})
    logged = set(out["added"]) | set(out["removed"])
    dated = date_added.reindex(members).dropna()
    candidates = dated.loc[[m for m in dated.index if m not in logged]]
    unmatched = _unmatched_adds(members, out)
    window = pd.Timedelta(days=RENAME_LINK_DAYS)
    first = pd.Timestamp(start)

    near: dict[int, list[str]] = {
        label: [m for m, day in candidates.items() if abs(day - out.at[label, "date"]) <= window]
        for label in unmatched
        if out.at[label, "date"] >= first
    }
    claims: dict[str, int] = {}
    for found in near.values():
        for member in found:
            claims[member] = claims.get(member, 0) + 1
    linked: list[dict[str, str]] = []
    for label, found in near.items():
        if len(found) == 1 and claims[found[0]] == 1:
            linked.append(
                {
                    "logged_as": str(out.at[label, "added"]),
                    "ticker": found[0],
                    "date": out.at[label, "date"].date().isoformat(),
                    "label": label,
                }
            )
            out.at[label, "added"] = found[0]
    linked.sort(key=lambda row: row["date"])
    linked_labels = {row.pop("label") for row in linked}
    left = [label for label in unmatched if label not in linked_labels]
    linked_members = {row["ticker"] for row in linked}
    notes = {
        "linked": linked,
        "unmatched_adds": sorted(
            (out.at[label, "date"].date().isoformat(), str(out.at[label, "added"]))
            for label in left
        ),
        "unlogged_dated_members": {
            m: day.date().isoformat() for m, day in candidates.items() if m not in linked_members
        },
    }
    return out, notes


def course_membership(cfg: StudyConfig, pages: WikipediaPages):
    """Current members, change log, sectors, membership spells and rename notes."""
    current, changes = uni.fetch_sp500_changes(pages.read_html)
    changes = clean_changes(changes)
    tables = pages.read_html(uni.SP500_URL)
    sectors = parse_sectors(tables)
    logged = changes
    changes, notes = link_renames(current, logged, parse_date_added(tables), cfg.data.start)
    membership = uni.build_membership(current, changes, cfg.data.start, cfg.data.end)
    notes["membership_as_logged"] = uni.build_membership(
        current, logged, cfg.data.start, cfg.data.end
    )
    return current, changes, sectors, membership, notes


def build_universe(
    rows: pd.DataFrame, membership: pd.DataFrame, cfg: StudyConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    aligned = align_to_calendar(rows, trading_calendar(rows))
    return aligned, uni.sp500_universe_table(aligned, membership, cfg.universe)


def check_coverage(requested: int, with_rows: int) -> str | None:
    share = with_rows / requested if requested else 0.0
    if share < MIN_TICKER_SHARE:
        return (
            f"only {with_rows} of {requested} tickers ({share:.0%}) have any price row; "
            f"fewer than {MIN_TICKER_SHARE:.0%} means a throttled or failed pull. Wait and "
            "run `make data` again (completed years are kept in the cache)."
        )
    return None


def check_panel(rows: pd.DataFrame, end: date) -> list[str]:
    if rows.empty:
        return ["the price panel is empty"]
    if rows["date"].max() < pd.Timestamp(end - timedelta(days=STALE_DAYS)):
        return [
            f"the price panel ends on {rows['date'].max().date()}, more than {STALE_DAYS} "
            f"days before data.end {end}"
        ]
    return []


def check_universe(sizes: pd.Series) -> list[str]:
    lo, hi = UNIVERSE_MEDIAN_RANGE
    medians = sizes.groupby(sizes.index.year).median()
    medians = medians.loc[medians.index >= UNIVERSE_CHECK_FROM_YEAR]
    if medians.empty:
        return [f"the universe has no day from {UNIVERSE_CHECK_FROM_YEAR} on"]
    bad = medians.loc[(medians < lo) | (medians > hi)]
    return [
        f"median universe size in {year} is {value:.0f}, outside {lo} to {hi}"
        for year, value in bad.items()
    ]


def _summary(
    *,
    vintage: str,
    current: list[str],
    changes: pd.DataFrame,
    sectors: pd.DataFrame,
    membership: pd.DataFrame,
    rows: pd.DataFrame,
    aligned: pd.DataFrame,
    table: pd.DataFrame,
    renames: dict[str, Any],
    priced: dict[str, Any],
) -> dict[str, Any]:
    requested = sorted(set(membership["id"]))
    with_rows = set(rows["id"].astype(str))
    sizes = table.sum(axis=1).astype(int)
    late = sizes.loc[sizes.index >= REPORT_FROM]
    year_end = sizes.groupby(sizes.index.year).tail(1)

    long = uni.universe_to_long(table)
    held = long.merge(aligned[["date", "id", "ret"]], on=["date", "id"], how="left")
    held = held.loc[held["date"] >= REPORT_FROM]
    big = held.loc[held["ret"].abs() > LARGE_RETURN]
    top = big.reindex(big["ret"].abs().sort_values(ascending=False).index).head(5)

    sector_of = sectors.set_index("id")["sector"]
    current_ids = sorted({uni.normalise_ticker(t) for t in current})
    with_sector = sector_of.reindex(current_ids).notna()
    last_day = table.index[-1]
    last_members = table.columns[table.loc[last_day].to_numpy(dtype=bool)]

    return {
        "vintage": vintage,
        "tickers_requested": len(requested),
        "tickers_with_rows": len(with_rows & set(requested)),
        "tickers_with_rows_share": round(len(with_rows & set(requested)) / len(requested), 4),
        "rows": int(len(rows)),
        "first_date": rows["date"].min().date().isoformat(),
        "last_date": rows["date"].max().date().isoformat(),
        "trading_days": int(len(table.index)),
        "universe_from_2010": {
            "min": int(late.min()),
            "median": float(late.median()),
            "max": int(late.max()),
            "min_date": late.idxmin().date().isoformat(),
        },
        "universe_year_end": {
            str(day.year): {"date": day.date().isoformat(), "size": int(n)}
            for day, n in year_end.items()
        },
        "universe_last_day": {"date": last_day.date().isoformat(), "size": int(sizes.iloc[-1])},
        "universe_stock_days_from_2010": int(len(held)),
        "stocks_ever_in_universe": int(table.any(axis=0).sum()),
        "membership_spells": int(len(membership)),
        "change_log_entries": int(len(changes)),
        "change_log_entries_before_2007": int((changes["date"] < "2007-01-01").sum()),
        "current_members": len(current_ids),
        "current_members_with_sector_share": round(float(with_sector.mean()), 4),
        "universe_last_day_with_sector_share": round(
            float(sector_of.reindex(last_members).notna().mean()), 4
        ),
        "membership_renames": renames,
        "members_priced": priced,
        "large_returns_from_2010": {
            "threshold": LARGE_RETURN,
            "count": int(len(big)),
            "largest": {
                str(k + 1): {
                    "date": r.date.date().isoformat(),
                    "id": str(r.id),
                    "ret": round(float(r.ret), 4),
                }
                for k, r in enumerate(top.itertuples(index=False))
            },
        },
    }


def _members_priced(
    membership: pd.DataFrame, rows: pd.DataFrame, calendar: pd.DatetimeIndex
) -> dict[str, Any]:
    """Index members and how many have a price, on the first trading day of 2010, of every
    fifth year after it, and on the last day."""
    late = calendar[calendar >= REPORT_FROM]
    firsts = pd.Series(late, index=late).groupby(late.year).first()
    days = [d for year, d in firsts.items() if (year - REPORT_FROM.year) % 5 == 0]
    if late[-1] not in days:
        days.append(late[-1])
    out: dict[str, Any] = {}
    for position, day in enumerate(days):
        inside = membership.loc[(membership["start"] <= day) & (day < membership["end"]), "id"]
        members = set(inside.astype(str))
        have = set(rows.loc[rows["date"] == day, "id"].astype(str))
        key = "last" if position == len(days) - 1 else str(day.year)
        out[key] = {
            "date": day.date().isoformat(),
            "members": len(members),
            "priced": len(members & have),
            "share": round(len(members & have) / len(members), 4) if members else None,
        }
    return out


def rename_summary(
    notes: Mapping[str, Any],
    current: list[str],
    membership: pd.DataFrame,
    rows: pd.DataFrame,
    table: pd.DataFrame,
    cfg: StudyConfig,
) -> dict[str, Any]:
    """The rename links, their effect on the universe in stock-days, and two upper bounds
    on what may remain: current members without a log row before their "Date added", and
    former members whose prices begin well after their spell does."""
    start = cfg.data.start
    current_ids = {uni.normalise_ticker(t) for t in current}
    _, as_logged = build_universe(rows, notes["membership_as_logged"], cfg)
    late = table.index >= REPORT_FROM
    same = as_logged.reindex(index=table.index, columns=table.columns).eq(True)
    removed = (same.to_numpy() & ~table.to_numpy(dtype=bool))[late].sum()
    added = (~same.to_numpy() & table.to_numpy(dtype=bool))[late].sum()
    total = int(table.to_numpy(dtype=bool)[late].sum())

    before: dict[str, int] = {}
    for member, day in notes["unlogged_dated_members"].items():
        if member in table.columns:
            early = late & (table.index < pd.Timestamp(day))
            count = int(table.loc[early, member].sum())
            if count:
                before[member] = count
    unmatched = notes["unmatched_adds"]

    first_day = pd.Timestamp(start)
    first_price = rows.groupby("id")["date"].min()
    spell_start = membership.groupby("id")["start"].min()
    former = [
        str(i)
        for i in spell_start.index[spell_start <= first_day]
        if i not in current_ids
        and i in first_price.index
        and first_price[i] > first_day + pd.Timedelta(days=LATE_PRICE_DAYS)
        and i in table.columns
    ]
    former_days = {i: int(table.loc[late, i].sum()) for i in former}
    former_days = {i: n for i, n in sorted(former_days.items()) if n}
    return {
        "tolerance_days": RENAME_LINK_DAYS,
        "n_linked": len(notes["linked"]),
        "linked": {row["ticker"]: f'{row["logged_as"]}, {row["date"]}' for row in notes["linked"]},
        "linked_text": ", ".join(
            f'{row["ticker"]} (logged as {row["logged_as"]}, {row["date"]})'
            for row in notes["linked"]
        ),
        "stock_days_removed_from_2010": int(removed),
        "stock_days_added_from_2010": int(added),
        "n_unmatched_adds": sum(day >= start.isoformat() for day, _ in unmatched),
        "n_unmatched_adds_from_2010": sum(
            day >= REPORT_FROM.date().isoformat() for day, _ in unmatched
        ),
        "unmatched_adds_text": ", ".join(
            f"{ticker} ({day})" for day, ticker in unmatched if day >= start.isoformat()
        ),
        "n_unlogged_members_before_date": len(before),
        "unlogged_stock_days_before_date_from_2010": int(sum(before.values())),
        "unlogged_share_of_universe_from_2010": round(sum(before.values()) / total, 5),
        "unlogged_members_before_date": dict(sorted(before.items())),
        "n_former_members_priced_late": len(former_days),
        "former_priced_late_stock_days_from_2010": int(sum(former_days.values())),
        "former_priced_late_share_of_universe_from_2010": round(
            sum(former_days.values()) / total, 5
        ),
        "former_members_priced_late": former_days,
        "bound_share_of_universe_from_2010": round(
            (sum(before.values()) + sum(former_days.values())) / total, 5
        ),
    }


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def run(cfg: StudyConfig, results: Path) -> dict[str, Any]:
    """The whole data step; raises ``DataCheckError`` when a check fails."""
    end = cfg.data.end
    out = processed_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    pages = WikipediaPages()

    current, changes, sectors, membership, notes = course_membership(cfg, pages)
    membership.to_parquet(out / "membership.parquet", index=False)
    sectors.to_parquet(out / "sectors.parquet", index=False)
    ids = set(membership["id"])
    print(
        f"Wikipedia: {len(current)} current members, {len(changes)} changes, "
        f"{len(membership)} spells of {len(ids)} tickers"
    )

    source = YFinanceSource(lambda: sorted(ids), span_start=cfg.data.start)
    hit = find_cache(source, cfg.data.start, end, cfg.data.cache_dir)
    vintage = hit.name if hit is not None else source.vintage()
    written = None if hit is not None else Path(cfg.data.cache_dir) / source.name / vintage
    panel = load_or_fetch(source, cfg.data.start, end, cfg.data.cache_dir)
    rows = panel.rows.loc[panel.rows["id"].isin(ids)]
    rows = rows.loc[rows["date"] <= pd.Timestamp(end)].reset_index(drop=True)

    with_rows = len(set(rows["id"]) & ids)
    problem = check_coverage(len(ids), with_rows)
    if problem:
        if written is not None and (written / MANIFEST).exists():
            # so that a pull this short is not read as a cache hit next time
            (written / MANIFEST).replace(written / "manifest.rejected.json")
        raise DataCheckError(problem)
    print(f"prices: {len(rows):,} rows, {with_rows} of {len(ids)} tickers have rows")

    problems = check_panel(rows, end)
    if problems:
        raise DataCheckError("; ".join(problems))
    aligned, table = build_universe(rows[UNIVERSE_COLUMNS], membership, cfg)
    sizes = table.sum(axis=1)
    problems = check_universe(sizes)
    if problems:
        raise DataCheckError("; ".join(problems))

    summary = _summary(
        vintage=vintage,
        current=current,
        changes=changes,
        sectors=sectors,
        membership=membership,
        rows=rows,
        aligned=aligned,
        table=table,
        renames=rename_summary(notes, current, membership, rows[UNIVERSE_COLUMNS], table, cfg),
        priced=_members_priced(membership, rows, table.index),
    )
    summary["universe_rule"] = {
        "min_history_days": cfg.universe.min_history_days,
        "liquidity_window": cfg.universe.liquidity_window,
        "min_median_dollar_volume": cfg.universe.min_median_dollar_volume,
        "min_median_dollar_volume_millions": cfg.universe.min_median_dollar_volume / 1e6,
    }
    uni.universe_to_long(table).to_parquet(out / "universe.parquet", index=False)
    _write_json(out / "data.json", summary)
    _write_json(results, summary)
    return summary
