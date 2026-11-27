import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from matplotlib.ticker import PercentFormatter


def input_file(arg: str) -> Path:
    """
    Enforces invariants on the input file.
    """
    path = Path(arg)

    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Input file `{path}` not found")

    return path


def output_directory(arg: str) -> Path:
    """
    Enforces invariants on the output file.
    """
    path = Path(arg)

    if path.is_file():
        raise argparse.ArgumentTypeError("Cannot output to singular file")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise argparse.ArgumentTypeError(f"Failed to create parents for `{path}`")

    return path


def relative_growth_plot(df, path: Path):
    COLS = ["flops_per_sample", "samples_per_base", "flops_per_base"]
    rel = (
        df.select("bps", *[pl.col(c) / pl.col(c).first() for c in COLS])
        .unpivot(index="bps", on=COLS, variable_name="quantity", value_name="relative")
        .with_columns(
            pl.col("quantity").replace_strict(
                {
                    "flops_per_sample": "FLOPs / sample",
                    "samples_per_base": "samples / base",
                    "flops_per_base": "FLOPs / base",
                }
            )
        )
    )
    fig, ax = plt.subplots()
    sns.lineplot(
        rel,
        x="bps",
        y="relative",
        hue="quantity",
        marker="o",
        ax=ax,
        lw=2,
        legend=True,
        errorbar=None,
    )
    ax.axhline(1, ls="--", lw=1, color="grey", zorder=1)
    ax.set_xticks(df["bps"].to_list())
    ax.set(xlabel="Translocation speed (bps)", ylabel="Change relative to 250 bps")
    ax.set_xlim(df["bps"].min() - 15, df["bps"].max() + 15)
    ax.legend(title=None)
    fig.savefig(path.joinpath("relative_growth.svg"))


def bracket_uncertainty_plot(df, path: Path):
    target = df["target"][0]
    fig, ax = plt.subplots()
    ax.axhline(
        target, ls="--", lw=1, color="grey", zorder=1, label=f"Target {target:.0%}"
    )
    for side, dx, label in (("lo", -7, "Smaller Model"), ("hi", 7, "Larger Model")):
        ax.errorbar(
            (df["bps"] + dx).to_list(),
            df[f"{side}_accuracy"].to_list(),
            yerr=(1.96 * df[f"{side}_stderr"]).to_list(),
            fmt="o",
            label=label,
        )

    ax.set_xticks(df["bps"].to_list())
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set(xlabel="Translocation speed (bps)", ylabel="Accuracy")
    ax.legend(title=None)
    fig.savefig(path.joinpath("bracket_accuracy.svg"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_csv", type=input_file)
    p.add_argument("output_dir", type=output_directory)
    args = p.parse_args()

    sns.set_theme("paper")

    df = pl.read_csv(args.input_csv)
    relative_growth_plot(df, args.output_dir)
    bracket_uncertainty_plot(df, args.output_dir)


if __name__ == "__main__":
    main()
