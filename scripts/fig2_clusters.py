"""Figure 2: stocks clustered (k-means) on their factor loadings, against their GICS sectors.

Reads data/derived and the sector table; writes figures/fig2_clusters.png and
results/fig2.json. Panel (a) shows mean loadings by sector, panel (b) sectors by cluster.
"""

from __future__ import annotations

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score

from residarb import figstyle
from residarb.config import load_config
from residarb.pipeline import load_study

UNKNOWN = "Unknown"
N_PERM = 2000
PERM_SEED = 2
N_STARTS = 500
CLUSTER_COMPONENTS = (1, 2, 3, 4)  # zero-based: components 2 to 5


def standardise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std(axis=0)
    sd[sd == 0] = 1.0
    return (x - x.mean(axis=0)) / sd


def kmeans_starts(x: np.ndarray, k: int, n_starts: int = N_STARTS) -> tuple[np.ndarray, np.ndarray]:
    """Labels and inertia of k-means from each single start, seeds 0 to n_starts - 1."""
    z = standardise(x)
    labels = np.empty((n_starts, len(z)), dtype=int)
    inertia = np.empty(n_starts)
    for seed in range(n_starts):
        km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(z)
        labels[seed], inertia[seed] = km.labels_, km.inertia_
    return labels, inertia


def best_start(inertia: np.ndarray) -> int:
    return int(np.argmin(inertia))


def kmeans_labels(x: np.ndarray, k: int, n_starts: int = N_STARTS) -> np.ndarray:
    labels, inertia = kmeans_starts(x, k, n_starts)
    return labels[best_start(inertia)]


def ward_labels(x: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(standardise(x))


def purities(truth: np.ndarray, pred: np.ndarray, names: list) -> np.ndarray:
    """For each label in ``names``, the largest share of its members in one cluster."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    out = np.empty(len(names))
    for i, name in enumerate(names):
        members = pred[truth == name]
        out[i] = np.bincount(members).max() / len(members)
    return out


def permutation_null(
    truth: np.ndarray, pred: np.ndarray, names: list, n_perm: int, rng: np.random.Generator
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Adjusted Rand index and purities, observed and under permutations of ``truth``."""
    truth = np.asarray(truth)
    observed = float(adjusted_rand_score(truth, pred))
    pur = purities(truth, pred, names)
    null = np.empty(n_perm)
    pur_null = np.empty((n_perm, len(names)))
    for b in range(n_perm):
        shuffled = rng.permutation(truth)
        null[b] = adjusted_rand_score(shuffled, pred)
        pur_null[b] = purities(shuffled, pred, names)
    return observed, null, pur, pur_null


def ari_null(
    truth: np.ndarray, pred: np.ndarray, n_perm: int, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
    truth = np.asarray(truth)
    observed = float(adjusted_rand_score(truth, pred))
    null = np.array([adjusted_rand_score(rng.permutation(truth), pred) for _ in range(n_perm)])
    return observed, null


def contingency_stack(truth: np.ndarray, pred: np.ndarray, n_truth: int, n_pred: int) -> np.ndarray:
    """Count tables (B x n_truth x n_pred) of each row of ``truth`` against ``pred``."""
    truth = np.atleast_2d(truth)
    b = truth.shape[0]
    flat = (np.arange(b)[:, None] * n_truth + truth) * n_pred + np.asarray(pred)[None, :]
    return np.bincount(flat.ravel(), minlength=b * n_truth * n_pred).reshape(b, n_truth, n_pred)


def ari_from_tables(tables: np.ndarray) -> np.ndarray:
    """Adjusted Rand index of each count table in a B x r x c stack."""
    tables = np.asarray(tables, dtype=float)

    def pairs(v: np.ndarray) -> np.ndarray:
        return v * (v - 1) / 2

    n = tables.sum(axis=(1, 2))
    index = pairs(tables).sum(axis=(1, 2))
    rows = pairs(tables.sum(axis=2)).sum(axis=1)
    cols = pairs(tables.sum(axis=1)).sum(axis=1)
    expected = rows * cols / pairs(n)
    return (index - expected) / ((rows + cols) / 2 - expected)


def start_spread(
    truth: np.ndarray, label_matrix: np.ndarray, perm_truth: np.ndarray
) -> dict[str, np.ndarray]:
    """Per start: the index, its permuted 99th percentile, and sectors above their own."""
    truth = np.asarray(truth)
    n_truth = int(truth.max()) + 1
    n_starts = len(label_matrix)
    ari = np.empty(n_starts)
    ari_p99 = np.empty(n_starts)
    n_above = np.empty(n_starts, dtype=int)
    for s, pred in enumerate(label_matrix):
        n_pred = int(pred.max()) + 1
        obs = contingency_stack(truth, pred, n_truth, n_pred)[0]
        null = contingency_stack(perm_truth, pred, n_truth, n_pred)
        ari[s] = ari_from_tables(obs[None])[0]
        ari_p99[s] = np.quantile(ari_from_tables(null), 0.99)
        pur = obs.max(axis=1) / obs.sum(axis=1)
        pur_null = null.max(axis=2) / null.sum(axis=2)
        n_above[s] = int(np.sum(pur > np.quantile(pur_null, 0.99, axis=0)))
    return {"ari": ari, "ari_p99": ari_p99, "n_above": n_above}


def perm_p_value(observed: float, null: np.ndarray) -> float:
    null = np.asarray(null)
    return float((np.sum(null >= observed) + 1) / (len(null) + 1))


def sector_labels(ids: np.ndarray, sector_of: dict) -> np.ndarray:
    out = [sector_of.get(i) for i in ids]
    return np.array([s if isinstance(s, str) and s else UNKNOWN for s in out], dtype=object)


def drop_unlabelled(sectors: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    keep = np.asarray(sectors) != UNKNOWN
    return (np.asarray(sectors)[keep], *(np.asarray(a)[keep] for a in arrays))


def diagonal_order(counts: np.ndarray) -> np.ndarray:
    """Column order that puts the best one-to-one match of rows to columns on the diagonal."""
    counts = np.asarray(counts, dtype=float)
    rows, cols = linear_sum_assignment(counts, maximize=True)
    assigned = cols[np.argsort(rows)]
    taken = set(assigned.tolist())
    rest = [c for c in range(counts.shape[1]) if c not in taken]
    return np.concatenate([assigned, np.array(rest, dtype=int)]).astype(int)


def crosstab(rows: np.ndarray, cols: np.ndarray, row_names: list, n_cols: int) -> np.ndarray:
    table = np.zeros((len(row_names), n_cols), dtype=int)
    index = {name: i for i, name in enumerate(row_names)}
    for r, c in zip(rows, cols, strict=True):
        if r in index:
            table[index[r], int(c)] += 1
    return table


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def estimated_days(beta: np.ndarray) -> np.ndarray:
    return np.isfinite(beta).all(axis=2).any(axis=1)


def day_loadings(beta: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    b = beta[t]
    cols = np.flatnonzero(np.isfinite(b).all(axis=1))
    return cols, b[cols]


def agreement(sectors: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> dict:
    assert not (sectors == UNKNOWN).any()
    ari, null = ari_null(sectors, labels, N_PERM, rng)
    return {
        "ari": ari,
        "null_mean": float(null.mean()),
        "null_p99": float(np.quantile(null, 0.99)),
        "p_value": perm_p_value(ari, null),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    load_config(parser.parse_args().config)

    figstyle.apply()
    study = load_study("data/derived", signals=False, books=False)
    beta_all = study.factors.beta
    sector_table = pd.read_parquet("data/processed/yfinance/sectors.parquet")
    sector_of = dict(zip(sector_table["id"], sector_table["sector"], strict=True))

    rng = np.random.default_rng(PERM_SEED)
    has_est = estimated_days(beta_all)

    t = int(np.flatnonzero(has_est)[-1])
    cols_all, beta_est = day_loadings(beta_all, t)
    sectors, beta = drop_unlabelled(sector_labels(study.ids[cols_all], sector_of), beta_est)
    n_without = len(cols_all) - len(sectors)
    n = len(sectors)
    known_names = sorted(set(sectors))
    k = len(known_names)
    start_labels, start_inertia = kmeans_starts(beta[:, CLUSTER_COMPONENTS], k)
    best = best_start(start_inertia)
    labels = start_labels[best]
    # A fresh generator with the same seed: the same permutations as the null below.
    codes = np.searchsorted(known_names, sectors)
    perm_rng = np.random.default_rng(PERM_SEED)
    perm_codes = np.stack([perm_rng.permutation(codes) for _ in range(N_PERM)])
    spread = start_spread(codes, start_labels, perm_codes)
    ari, null, purity_raw, purity_null = permutation_null(sectors, labels, known_names, N_PERM, rng)
    main_res = {
        "ari": ari,
        "null_mean": float(null.mean()),
        "null_p99": float(np.quantile(null, 0.99)),
        "p_value": perm_p_value(ari, null),
    }
    chance_mean = purity_null.mean(axis=0)
    chance_p99 = np.quantile(purity_null, 0.99, axis=0)

    all5 = agreement(sectors, kmeans_labels(beta, k), rng)
    ward = agreement(sectors, ward_labels(beta[:, CLUSTER_COMPONENTS], k), rng)
    past = {}
    for year in (2015, 2020):
        ty = int(np.flatnonzero((study.dates.year == year) & has_est)[-1])
        cy, by = day_loadings(beta_all, ty)
        sy, by = drop_unlabelled(sector_labels(study.ids[cy], sector_of), by)
        ky = len(set(sy))
        res = agreement(sy, kmeans_labels(by[:, CLUSTER_COMPONENTS], ky), rng)
        res.update({"date": study.dates[ty], "stocks": len(sy), "k": ky})
        past[year] = res

    counts = crosstab(sectors, labels, known_names, k)
    size = counts.sum(axis=1)
    purity = counts.max(axis=1) / size
    assert np.allclose(purity, purity_raw)
    row_order = np.lexsort((np.array(known_names), -purity))
    names = [known_names[i] for i in row_order]
    counts, size, purity = counts[row_order], size[row_order], purity[row_order]
    chance_mean, chance_p99 = chance_mean[row_order], chance_p99[row_order]
    col_order = diagonal_order(counts)
    counts = counts[:, col_order]
    shares = counts / counts.sum(axis=1, keepdims=True)
    z = standardise(beta)
    mean_z = np.vstack([z[sectors == nm].mean(axis=0) for nm in names])
    date_str = str(study.dates[t].date())

    row_labels = [f"{nm} ({s})" for nm, s in zip(names, size, strict=True)]
    fig = plt.figure(figsize=(11, 6.6))
    grid = fig.add_gridspec(
        2, 2, width_ratios=[5, k], height_ratios=[1, 0.035], wspace=0.1, hspace=0.34
    )
    ax_a, ax_b = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    cax_a, cax_b = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    for ax in (ax_a, ax_b):
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

    vmax = float(np.ceil(np.abs(mean_z).max() * 10) / 10)
    im_a = ax_a.imshow(mean_z, cmap=figstyle.DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mean_z.shape[0]):
        for j in range(mean_z.shape[1]):
            v = mean_z[i, j]
            ax_a.text(
                j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 * vmax else figstyle.TEXT,
            )  # fmt: skip
    ax_a.set_xticks(range(5), [str(c + 1) for c in range(5)])
    ax_a.set_yticks(range(len(row_labels)), row_labels)
    ax_a.set_xlabel("component (1 = market-like)")
    ax_a.set_title(
        f"(a) Mean standardised loading\nby sector and component\n{date_str}, N = {n} stocks"
    )
    cb_a = fig.colorbar(im_a, cax=cax_a, orientation="horizontal")
    cb_a.set_label("mean loading, in cross-sectional s.d. (z-score)")
    cb_a.outline.set_visible(False)

    greys = LinearSegmentedColormap.from_list(
        "grey_ramp",
        ["#ffffff", figstyle.GRID, figstyle.MUTED, figstyle.TEXT_SECONDARY, figstyle.TEXT],
    )
    im_b = ax_b.imshow(100 * shares, cmap=greys, vmin=0, vmax=100, aspect="auto")
    for i in range(counts.shape[0]):
        for j in range(k):
            c = counts[i, j]
            if c:
                ax_b.text(
                    j, i, str(c), ha="center", va="center", fontsize=8,
                    color="white" if shares[i, j] > 0.45 else figstyle.TEXT,
                )  # fmt: skip
    ax_b.set_xticks(range(k), [str(c + 1) for c in range(k)])
    ax_b.set_yticks(range(len(row_labels)), [])
    ax_b.set_xlabel(
        "k-means cluster on components 2 to 5\n"
        "(columns ordered by the best one-to-one match to the rows)"
    )
    ax_b.set_title(
        f"(b) Sectors against k-means clusters\n{date_str}, N = {n} stocks\n"
        f"adjusted Rand index {main_res['ari']:.2f} "
        f"(permuted sectors: 99th pct. {main_res['null_p99']:.3f})"
    )
    cb_b = fig.colorbar(im_b, cax=cax_b, orientation="horizontal")
    cb_b.set_label("share of the sector's stocks in the cluster (%); cells give counts")
    cb_b.outline.set_visible(False)
    figstyle.save(fig, "figures/fig2_clusters.png")

    above = purity > chance_p99
    assert int(above.sum()) == spread["n_above"][best]
    assert np.isclose(spread["ari"][best], main_res["ari"])
    out: dict = {
        "date": study.dates[t],
        "stocks": len(cols_all),
        "stocks_with_sector": n,
        "n_without_sector": n_without,
        "k": k,
        "n_permutations": N_PERM,
        "ari": main_res["ari"],
        "ari_null_mean": main_res["null_mean"],
        "ari_null_p99": main_res["null_p99"],
        "ari_p_value": main_res["p_value"],
        "share_on_diagonal": float(np.trace(counts) / counts.sum()),
        "share_positive_component1": float(np.mean(beta[:, 0] > 0)),
        "component_sign_convention": (
            "each eigenvector flipped so its entries sum to a positive number; "
            "only contrasts within a component are meaningful"
        ),
        "n_sectors_purity_above_chance_p99": int(above.sum()),
        "sectors_purity_not_above_chance_p99": "; ".join(
            nm for nm, a in zip(names, above, strict=True) if not a
        ) or "none",
        "n_starts": N_STARTS,
        "kmeans_rule": (
            f"lowest inertia over {N_STARTS} single k-means++ starts, seeds 0 to "
            f"{N_STARTS - 1}; the same rule for every k-means clustering here"
        ),
        "kmeans_best_seed": best,
        "kmeans_best_inertia": float(start_inertia[best]),
        "ari_starts_min": float(spread["ari"].min()),
        "ari_starts_median": float(np.median(spread["ari"])),
        "ari_starts_max": float(spread["ari"].max()),
        "ari_starts_share_above_p99": float(np.mean(spread["ari"] > spread["ari_p99"])),
        "n_sectors_purity_above_chance_p99_starts_min": int(spread["n_above"].min()),
        "n_sectors_purity_above_chance_p99_starts_max": int(spread["n_above"].max()),
        "starts_null_note": (
            "every start is judged against its own 99th percentiles over the same "
            f"{N_PERM} permutations of the sector labels as the reported clustering"
        ),
        "check_ari_all5": all5["ari"],
        "check_ari_all5_null_p99": all5["null_p99"],
        "check_ari_ward": ward["ari"],
        "check_ari_ward_null_p99": ward["null_p99"],
        "other_dates_note": (
            "2015 and 2020 checks use today's sector labels on the stocks still listed "
            "today (survivors only), not point-in-time labels"
        ),
    }
    for year, res in past.items():
        out[f"check_ari_{year}"] = res["ari"]
        out[f"check_ari_{year}_null_p99"] = res["null_p99"]
        out[f"check_date_{year}"] = res["date"]
        out[f"check_stocks_{year}"] = res["stocks"]
        out[f"check_k_{year}"] = res["k"]
    for nm, s_, p, cm, cp in zip(names, size, purity, chance_mean, chance_p99, strict=True):
        out[f"size_{slug(nm)}"] = int(s_)
        out[f"purity_{slug(nm)}"] = float(p)
        out[f"purity_chance_{slug(nm)}"] = float(cm)
        out[f"purity_chance_p99_{slug(nm)}"] = float(cp)
        out[f"purity_margin_p99_{slug(nm)}"] = float(p - cp)
    for i in range(3):
        out[f"most_recoverable_{i + 1}"] = names[i]
        out[f"most_recoverable_{i + 1}_purity"] = float(purity[i])
        out[f"least_recoverable_{i + 1}"] = names[-1 - i]
        out[f"least_recoverable_{i + 1}_purity"] = float(purity[-1 - i])
    far = np.abs(mean_z[:, CLUSTER_COMPONENTS])
    for i in range(2):
        c = int(np.argmax(far[i]))
        out[f"most_recoverable_{i + 1}_component"] = int(CLUSTER_COMPONENTS[c]) + 1
        out[f"most_recoverable_{i + 1}_component_abs_z"] = float(far[i, c])
    out["other_sectors_max_abs_z"] = float(far[2:].max())
    figstyle.write_results("fig2", out)


if __name__ == "__main__":
    main()
