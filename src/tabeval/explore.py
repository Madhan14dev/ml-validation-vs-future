"""Data exploration: yes rate over time, and experiment 6 (k-means clusters viewed with PCA)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from tabeval import plotting
from tabeval.features import prepare, select_features
from tabeval.schema import PERIOD, TARGET, YEAR, Group
from tabeval.splits import Split


# --- Yes rate over time ---------------------------------------------------------------


def yes_rate_by_period(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(PERIOD, sort=True)
        .agg(year=(YEAR, "first"), calls=(TARGET, "size"), yes=(TARGET, "sum"))
        .assign(yes_rate=lambda t: (t["yes"] / t["calls"]).round(4))
        .reset_index()
    )


def plot_yes_rate(table: pd.DataFrame, path: Path) -> Path:
    """Two panels on one time axis: calls per month, and the share of calls that said yes."""
    plotting.apply_style()
    fig, (ax_calls, ax_rate) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, height_ratios=(1, 1.3))
    x = np.arange(len(table))
    blue = plotting.SERIES[0]

    ax_calls.bar(x, table["calls"], width=0.8, color=blue, edgecolor=plotting.SURFACE, linewidth=2)
    ax_calls.set_title("Calls per month")
    ax_calls.set_ylabel("Calls")
    ax_calls.grid(axis="x", visible=False)

    overall = table["yes"].sum() / table["calls"].sum()
    ax_rate.plot(x, table["yes_rate"] * 100, color=blue, marker="o", markersize=5)
    ax_rate.axhline(overall * 100, color=plotting.TEXT_SECONDARY, linewidth=1, linestyle="--")
    ax_rate.text(len(table) - 0.5, overall * 100 + 1.5, f"All calls: {overall:.1%}",
                 ha="right", va="bottom", color=plotting.TEXT_SECONDARY)
    ax_rate.set_title("Share of calls that said yes")
    ax_rate.set_ylabel("Yes rate (%)")
    ax_rate.set_ylim(0, max(100, table["yes_rate"].max() * 105))
    ax_rate.grid(axis="x", visible=False)

    year_starts = [i for i in range(1, len(table)) if table["year"].iat[i] != table["year"].iat[i - 1]]
    for ax in (ax_calls, ax_rate):
        for i in year_starts:
            ax.axvline(i - 0.5, color=plotting.MUTED, linewidth=1)
    ax_rate.set_xticks(x, [p[5:] + ("\n" + p[:4] if i == 0 or i in year_starts else "")
                           for i, p in enumerate(table[PERIOD])])
    fig.suptitle("Fewer calls, far higher yes rate: the data drifts from 2008 to 2010",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    return plotting.save(fig, path)


# --- Experiment 6: clusters -----------------------------------------------------------


@dataclass(frozen=True)
class ClusterResult:
    k: int
    feature_groups: tuple[str, ...]
    silhouette: pd.DataFrame      # k -> silhouette score on a training sample
    profile: pd.DataFrame         # one row per cluster, training rows only
    labels: np.ndarray            # cluster of each training row
    coords: np.ndarray            # 2-D PCA coordinates of each training row
    explained_variance: tuple[float, float]


def cluster_customers(
    df: pd.DataFrame,
    split: Split,
    groups: set[Group],
    k_values: list[int],
    silhouette_sample: int,
    seed: int,
) -> ClusterResult:
    """Fit k-means and PCA on training rows only; pick k by silhouette on a training sample."""
    features = select_features(groups=groups)
    X = prepare(df, split, features).X_train

    rng = np.random.default_rng(seed)
    sample = rng.choice(len(X), size=min(silhouette_sample, len(X)), replace=False)
    scores = {}
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        scores[k] = silhouette_score(X[sample], labels[sample])
    best_k = max(scores, key=scores.get)

    labels = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit_predict(X)
    pca = PCA(n_components=2, random_state=seed).fit(X)

    train = df.iloc[split.train].assign(cluster=labels)
    return ClusterResult(
        k=best_k,
        feature_groups=tuple(sorted(g.value for g in groups)),
        silhouette=pd.DataFrame({"k": list(scores), "silhouette": np.round(list(scores.values()), 4)}),
        profile=_profile(train, features.numeric, features.categorical),
        labels=labels,
        coords=pca.transform(X),
        explained_variance=tuple(float(v) for v in pca.explained_variance_ratio_),
    )


def _profile(train: pd.DataFrame, numeric: tuple[str, ...], categorical: tuple[str, ...]) -> pd.DataFrame:
    grouped = train.groupby("cluster")
    profile = pd.DataFrame({"rows": grouped.size(), "yes_rate": grouped[TARGET].mean().round(4)})
    profile = profile.join(grouped[list(numeric)].mean().round(2))
    for col in categorical:
        profile[f"top_{col}"] = grouped[col].agg(lambda s: s.mode().iat[0])
    return profile.reset_index()


def plot_clusters(result: ClusterResult, path: Path, max_points: int = 4000, seed: int = 0) -> Path:
    """Small multiples: each panel highlights one cluster against all others in grey."""
    plotting.apply_style()
    rng = np.random.default_rng(seed)
    shown = rng.choice(len(result.coords), size=min(max_points, len(result.coords)), replace=False)
    coords, labels = result.coords[shown], result.labels[shown]

    cols = min(result.k, 4)
    rows = int(np.ceil(result.k / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), sharex=True, sharey=True,
                             squeeze=False)
    ev1, ev2 = result.explained_variance
    for c, ax in enumerate(axes.flat):
        if c >= result.k:
            ax.set_visible(False)
            continue
        mine = labels == c
        ax.scatter(coords[~mine, 0], coords[~mine, 1], s=4, color=plotting.MUTED, linewidths=0)
        ax.scatter(coords[mine, 0], coords[mine, 1], s=6, color=plotting.SERIES[0], linewidths=0)
        row = result.profile.loc[result.profile["cluster"] == c].iloc[0]
        ax.set_title(f"Cluster {c}: {row['rows']:,} rows, {row['yes_rate']:.1%} yes", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(f"PC1 ({ev1:.0%} of variance)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({ev2:.0%} of variance)")
    groups = " and ".join(result.feature_groups)
    fig.suptitle(f"k-means with k = {result.k} on {groups} features (training rows, PCA view)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return plotting.save(fig, path)
