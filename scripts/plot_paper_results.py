import argparse
import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns
from pathlib import Path


def relative_growth_plot(df, path: Path):
    COLS = ["flops_per_sample", "samples_per_base", "flops_per_base"]
    rel = df.select("bps", *[pl.col(c) / pl.col(c).first() for c in COLS]).unpivot(
        index="bps", on=COLS, variable_name="quantity", value_name="relative"
    )
    fig, ax = plt.subplots()
    sns.lineplot(
        rel, x="bps", y="relative", hue="quantity", marker="o", ax=ax, legend=False
    )
    fix.savefig("")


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_csv", type=input_file)
    p.add_argument("output_dir", type=output_directory)
    args = p.parse_args()

    df = pl.read_csv(path)
    sns.set_theme("paper")


if __name__ == "__main__":
    main()
