"""Command line: `python -m tabeval <command>` (or `tabeval <command>` once installed)."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from tabeval import data, explore, reporting
from tabeval.config import FIGURES_DIR, REPORTS_DIR, TABLES_DIR, load_base_config, load_yaml
from tabeval.schema import Group
from tabeval.splits import make_splits, summarise


def cmd_data(args: argparse.Namespace) -> None:
    cfg = load_base_config()
    path = data.download(cfg.data, force=args.force)
    print(f"OK  {path} (SHA-256 verified)")


def cmd_dictionary(_: argparse.Namespace) -> None:
    cfg = load_base_config()
    df = data.load_dataset(cfg.data)
    path = reporting.write_data_dictionary(df, REPORTS_DIR / "data_dictionary.md", cfg.data.sha256)
    print(f"OK  {path}")


def cmd_splits(_: argparse.Namespace) -> None:
    cfg = load_base_config()
    df = data.load_dataset(cfg.data)
    table = summarise(df, make_splits(df, cfg.splits, cfg.seed))
    path = reporting.write_table(table, TABLES_DIR / "splits.csv")
    print(table.to_string(index=False))
    print(f"OK  {path}")


def cmd_explore(_: argparse.Namespace) -> None:
    cfg = load_base_config()
    df = data.load_dataset(cfg.data)

    rates = explore.yes_rate_by_period(df)
    reporting.write_table(rates, TABLES_DIR / "yes_rate_by_month.csv")
    print(f"OK  {explore.plot_yes_rate(rates, FIGURES_DIR / 'yes_rate_over_time.png')}")

    exp = load_yaml("exp6_clusters")
    split = make_splits(df, cfg.splits, cfg.seed)[exp["split"]]
    result = explore.cluster_customers(
        df,
        split,
        groups={Group(g) for g in exp["feature_groups"]},
        k_values=list(exp["k_values"]),
        silhouette_sample=int(exp["silhouette_sample"]),
        seed=cfg.seed,
    )
    reporting.write_table(result.silhouette, TABLES_DIR / "exp6_silhouette.csv")
    reporting.write_table(result.profile, TABLES_DIR / "exp6_cluster_profile.csv")
    print(f"OK  {explore.plot_clusters(result, FIGURES_DIR / 'exp6_clusters_pca.png', seed=cfg.seed)}")
    print(f"    k = {result.k} chosen by silhouette; profiles in {TABLES_DIR / 'exp6_cluster_profile.csv'}")


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], None], str]] = {
    "data": (cmd_data, "download the UCI file and verify its checksum"),
    "dictionary": (cmd_dictionary, "write reports/data_dictionary.md"),
    "splits": (cmd_splits, "build every split and write reports/tables/splits.csv"),
    "explore": (cmd_explore, "yes rate over time and experiment 6 (k-means, PCA)"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tabeval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        if name == "data":
            p.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)
    COMMANDS[args.command][0](args)
    return 0
