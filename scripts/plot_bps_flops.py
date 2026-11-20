# CITE: AI
"""Plot how translocation speed (bps) and compute per base interact in a linear_neg sweep summary.

    uv run --with seaborn python scripts/plot_bps_flops.py

FLOPs/base = FLOPs/sample x samples/base. Faster translocation means fewer samples per
base, but the sweep also grew the model budget with bps, so the two pull in opposite
directions. The middle panel shows both factors indexed to the slowest speed.

Writes the combined three-panel figure to --out, and each panel on its own next to it
(<stem>_a.png, <stem>_b.png, <stem>_c.png). The standalone panel (b) is a simplified
version: same marked lines, plainer labels and fewer y ticks.
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, PercentFormatter

sys.path.insert(0, os.path.dirname(__file__))
from plot_sweep import INK, INK2, MUTED, SURFACE, k_fmt, style  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
MK = dict(marker="o", markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.5, lw=2)
XLABEL = "Translocation speed (bases / s)"


def finish(ax, df):
    ax.set_xlabel(XLABEL)
    ax.set_xticks(df["bps"])
    ax.grid(False, axis="x")
    sns.despine(ax=ax, left=True)


def indexed(df):
    """Each factor of FLOPs/base divided by its value at the slowest speed."""
    base = df.iloc[0]
    return pd.DataFrame(
        {
            "bps": df["bps"],
            "samples / base": df["samples_per_base"] / base["samples_per_base"],
            "FLOPs / sample": df["flops_per_sample"] / base["flops_per_sample"],
            "FLOPs / base": df["flops_per_base"] / base["flops_per_base"],
        }
    )


def panel_a(ax, df):
    """FLOPs per base vs bps, points annotated with layer widths."""
    sns.lineplot(data=df, x="bps", y="flops_per_base", color=BLUE, ax=ax, **MK)
    imin = df["flops_per_base"].idxmin()
    for i, r in df.iterrows():
        # Place each label off the line: above the first point, below the minimum,
        # up-left of points on the rising segment.
        off, ha = (
            ((0, 12), "center")
            if i == 0
            else ((0, -18), "center")
            if i == imin
            else ((-12, 14), "right")
        )
        txt = f"[{r['widths'].replace(' ', ', ')}]"
        if i == imin:
            txt += f"\nminimum {k_fmt(r['flops_per_base'])}"
        ax.annotate(
            txt,
            (r["bps"], r["flops_per_base"]),
            xytext=off,
            textcoords="offset points",
            ha=ha,
            va="center" if i not in (0, imin) else ("bottom" if i == 0 else "top"),
            fontsize=8.5,
            color=INK if i == imin else INK2,
            fontweight="bold" if i == imin else "normal",
        )
    ax.set_ylim(df["flops_per_base"].min() * 0.82, df["flops_per_base"].max() * 1.08)
    ax.set_xlim(df["bps"].min() - 40, df["bps"].max() + 30)
    ax.yaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.set_title("Compute per base")
    ax.set_ylabel("Forward FLOPs per base")
    finish(ax, df)


def panel_b(ax, df):
    """Decomposition, indexed to the slowest speed (detailed, for the combined figure)."""
    pal = {"samples / base": ORANGE, "FLOPs / sample": AQUA, "FLOPs / base": BLUE}
    idx = indexed(df).melt("bps", var_name="quantity", value_name="index")
    sns.lineplot(
        data=idx,
        x="bps",
        y="index",
        hue="quantity",
        palette=pal,
        hue_order=list(pal),
        ax=ax,
        legend=False,
        **MK,
    )
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    last = idx[idx["bps"] == df["bps"].max()]
    for _, r in last.iterrows():
        ax.annotate(
            f"{r['quantity']}  {r['index']:.2f}×",
            (r["bps"], r["index"]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=INK,
        )
    ax.set_xlim(df["bps"].min() - 30, df["bps"].max() + 110)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}×"))
    ax.set_title("FLOPs/base = FLOPs/sample × samples/base")
    ax.set_ylabel(f"Relative to {df['bps'].iloc[0]:.0f} bps")
    finish(ax, df)


def panel_b_simple(ax, df):
    """Simplified decomposition: same marked lines as panel_b, plainer labels, result label emphasised."""
    idx = indexed(df)
    x = idx["bps"]
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    lines = [  # (column, label, colour, emphasised)
        ("FLOPs / sample", "FLOPs / sample", AQUA, False),
        ("samples / base", "samples / base", ORANGE, False),
        ("FLOPs / base", "FLOPs / base", BLUE, True),
    ]
    for col, label, color, main in lines:
        y = idx[col]
        ax.plot(x, y, color=color, zorder=3 if main else 2, **MK)
        ax.annotate(
            f"{label}  {y.iloc[-1]:.2f}x",
            (x.iloc[-1], y.iloc[-1]),
            xytext=(10, 0),
            textcoords="offset points",
            va="center",
            fontsize=10 if main else 9,
            color=INK if main else INK2,
            fontweight="bold" if main else "normal",
        )
    ax.set_xlim(x.min() - 15, x.max() + 105)
    ax.set_yticks([0.5, 1, 1.5, 2])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_title("(FLOPs / base) by Component")
    ax.set_ylabel(f"Change rel to {x.iloc[0]:.0f} (bases / s)")
    finish(ax, df)


def panel_c(ax, df):
    """Accuracy at each speed."""
    sns.lineplot(data=df, x="bps", y="accuracy", color=BLUE, ax=ax, **MK)
    acc = df["accuracy"].tolist()
    for i, r in df.iterrows():
        # Above local peaks, below local dips.
        nb = [acc[j] for j in (i - 1, i + 1) if 0 <= j < len(acc)]
        up = r["accuracy"] >= max(nb)
        ax.annotate(
            f"{r['accuracy']:.1%}",
            (r["bps"], r["accuracy"]),
            xytext=(0 if up else -10, 11 if up else -11),
            textcoords="offset points",
            ha="center" if up else "right",
            va="bottom" if up else "top",
            fontsize=8.5,
            color=INK2,
        )
    ax.set_xlim(df["bps"].min() - 30, df["bps"].max() + 30)
    ax.set_ylim(df["accuracy"].min() - 0.006, df["accuracy"].max() + 0.006)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_title("Accuracy reached")
    ax.set_ylabel("Mean read identity")
    finish(ax, df)


def save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--summary", default="results/sweep_linear_neg_summary.csv")
    p.add_argument("--out", default="results/plots/bps_vs_flops_linear_neg.png")
    args = p.parse_args(argv)

    df = pd.read_csv(args.summary).sort_values("bps").reset_index(drop=True)
    style()

    # Combined figure.
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    panel_a(axes[0], df)
    panel_b(axes[1], df)
    panel_c(axes[2], df)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    # Align the title with the first panel's left edge, centred in the band above the panels.
    left = axes[0].get_position().x0
    top = max(ax.get_position().y1 for ax in axes) + 0.06  # clear the panel titles
    fig.suptitle(
        "Translocation speed compared with compute per base relationship (initial)",
        x=left,
        y=(top + 1) / 2,
        ha="left",
        va="center",
        fontsize=14,
        fontweight="bold",
    )
    save(fig, args.out)

    # Each panel on its own; (b) uses the simplified rendering.
    stem, ext = os.path.splitext(args.out)
    for suffix, draw, size in [
        ("a", panel_a, (6, 5)),
        ("b", panel_b_simple, (7.5, 5)),
        ("c", panel_c, (6, 5)),
    ]:
        fig, ax = plt.subplots(figsize=size)
        draw(ax, df)
        fig.tight_layout()
        save(fig, f"{stem}_{suffix}{ext}")


if __name__ == "__main__":
    main()
