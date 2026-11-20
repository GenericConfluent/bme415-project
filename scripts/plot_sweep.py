# CITE: AI
"""Plot results/sweep.jsonl to pick the cheapest configuration that reaches a target accuracy.

    uv run --with seaborn python scripts/plot_sweep.py --target 0.93

Writes four PNGs to results/plots/ (one set per translocation speed).
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator, PercentFormatter

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
# Fixed colour per distribution (colour follows the entity, not its rank).
PALETTE = {"normal": "#2a78d6", "linear_pos": "#eb6834", "linear_neg": "#1baf7a"}
EXTRA = ["#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def k_fmt(v, _=None):
    return f"{v / 1e6:.3g}M" if v >= 1e6 else f"{v / 1e3:.3g}k"


def load(path: str) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    df["widths_s"] = df["widths"].map(lambda w: "[" + ", ".join(map(str, w)) + "]")
    # Average seeds so each (bps, distribution, budget) is one configuration.
    keys = ["bps", "distribution", "budget", "widths_s"]
    num = ["conv_params", "params", "flops_per_base", "accuracy", "accuracy_median", "final_loss"]
    out = df.groupby(keys, as_index=False)[num].mean()
    out["widths"] = out["widths_s"].map(lambda s: [int(x) for x in s.strip("[]").split(", ")])
    return out


def palette_for(dists) -> dict:
    pal, extra = {}, iter(EXTRA)
    for d in dists:
        pal[d] = PALETTE.get(d) or next(extra)
    return pal


def cheapest_passing(df, target, by="flops_per_base"):
    ok = df[df["accuracy"] >= target]
    return ok.loc[ok.groupby("distribution")[by].idxmin()] if len(ok) else ok


def style():
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.8,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "font.family": "DejaVu Sans",
    })


def target_line(ax, target, label=True):
    ax.axhline(target, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    if label:
        ax.annotate(f"target {target:.0%}", xy=(0, target), xycoords=("axes fraction", "data"),
                    xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK2)


def curves(ax, df, x, pal):
    sns.lineplot(data=df, x=x, y="accuracy", hue="distribution", palette=pal, hue_order=list(pal),
                 marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                 lw=2, errorbar=None, legend=False, ax=ax, zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(True, which="major")
    sns.despine(ax=ax, left=True)


def legend(fig, pal, ncols=None, **kw):
    handles = [Line2D([], [], color=c, marker="o", lw=2, markersize=7, markeredgecolor=SURFACE, label=d)
               for d, c in pal.items()]
    fig.legend(handles=handles, ncols=ncols or len(pal), fontsize=9.5, handlelength=1.6, **kw)


def fig_overview(df, target, pal, title, path):
    """Accuracy against three measures of model size, full range."""
    xs = [("flops_per_base", "Forward FLOPs per base"),
          ("conv_params", "Conv-stack parameters"),
          ("params", "Total parameters (conv + head)")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), sharey=True)
    for i, (ax, (x, lab)) in enumerate(zip(axes, xs)):
        curves(ax, df, x, pal)
        target_line(ax, target, label=i == 0)
        ax.set_xlabel(lab)
        ax.set_ylabel("Mean read identity" if i == 0 else "")
        ax.set_title(lab)
    fig.suptitle(f"{title}: accuracy vs model size", x=0.01, ha="left", fontsize=14, fontweight="bold")
    legend(fig, pal, loc="upper right", bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_zoom(df, target, pal, title, path):
    """Accuracy vs FLOPs/base near the target, cheapest passing config labelled."""
    lo = target - 0.035
    near = df[df["accuracy"] >= lo]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    curves(ax, df, "flops_per_base", pal)
    target_line(ax, target)
    ax.set_ylim(lo, min(1.0, df["accuracy"].max() + 0.012))
    ax.set_xlim(near["flops_per_base"].min() / 1.25, near["flops_per_base"].max() * 1.25)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xlabel("Forward FLOPs per base (log scale)")
    ax.set_ylabel("Mean read identity")
    best = cheapest_passing(df, target).sort_values("flops_per_base")
    for j, (_, r) in enumerate(best.iterrows()):
        ax.scatter(r["flops_per_base"], r["accuracy"], s=190, facecolors="none",
                   edgecolors=pal[r["distribution"]], linewidths=2, zorder=4)
        ax.annotate(f"{r['distribution']}  {r['widths_s']}\n{k_fmt(r['flops_per_base'])} FLOPs/base · "
                    f"{r['accuracy']:.1%}",
                    xy=(r["flops_per_base"], r["accuracy"]),
                    xytext=[(-18, 42), (34, -52), (-24, 34)][j % 3], textcoords="offset points",
                    ha=["right", "left", "right"][j % 3], va="center", fontsize=9, color=INK,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=8))
    ax.set_title(f"{title}: cheapest configuration per distribution reaching {target:.0%}\n",
                 fontsize=13)
    ax.text(0, 1.02, "Ringed points are the lowest-FLOPs model at or above the target",
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    legend(ax, pal, loc="lower right", ncols=1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ranking(df, target, pal, title, path):
    """Configurations near/above the target ranked by compute."""
    d = df[df["accuracy"] >= target - 0.01].sort_values("flops_per_base").reset_index(drop=True)
    d["label"] = d["distribution"] + "  " + d["widths_s"]
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(d) + 2.2))
    sns.barplot(data=d, y="label", x="flops_per_base", hue="distribution", palette=pal,
                hue_order=list(pal), dodge=False, legend=False, width=0.62, ax=ax)
    passed = dict(zip(d["label"], d["accuracy"] >= target))
    for patch in ax.patches:
        if patch.get_width() == 0:
            continue
        lab = d["label"].iloc[int(round(patch.get_y() + patch.get_height() / 2))]
        if not passed[lab]:
            patch.set_alpha(0.3)
    xmax = d["flops_per_base"].max()
    for i, r in d.iterrows():
        ok = r["accuracy"] >= target
        ax.text(r["flops_per_base"] + xmax * 0.012, i,
                f"{r['accuracy']:.2%}" + ("  reaches target" if ok else "  below target"),
                va="center", fontsize=9, color=INK if ok else MUTED,
                fontweight="bold" if ok else "normal")
    ax.set_xlim(0, xmax * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(k_fmt))
    ax.set_xlabel("Forward FLOPs per base")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(False, axis="y")
    sns.despine(ax=ax, left=True)
    ax.set_title(f"{title}: configurations within 1 point of the {target:.0%} target, cheapest first\n",
                 fontsize=13)
    ax.text(0, 1.015, "Layer widths in brackets · solid bars reach the target, faded bars fall short",
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    legend(ax, pal, loc="upper right", ncols=1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_widths(df, target, pal, title, path):
    """Per-layer widths of every trial, one panel per distribution."""
    dists = [d for d in pal if d in set(df["distribution"])]
    best = cheapest_passing(df, target)
    best_keys = set(zip(best["distribution"], best["budget"]))
    fig, axes = plt.subplots(1, len(dists), figsize=(4.9 * len(dists), 4.8), sharey=True, squeeze=False)
    for ax, dist in zip(axes[0], dists):
        sub = df[df["distribution"] == dist].sort_values("conv_params")
        for _, r in sub.iterrows():
            layers = range(1, len(r["widths"]) + 1)
            is_best = (dist, r["budget"]) in best_keys
            ok = r["accuracy"] >= target
            sns.lineplot(x=list(layers), y=r["widths"], ax=ax, legend=False,
                         color=pal[dist] if ok else MUTED, lw=3.2 if is_best else 1.4,
                         alpha=1 if ok else 0.55, marker="o" if is_best else None, markersize=7,
                         markeredgecolor=SURFACE, zorder=4 if is_best else 2)
            if is_best:
                ax.text(0.03, 0.95, f"cheapest reaching target\n{r['widths_s']}\n"
                        f"{k_fmt(r['flops_per_base'])} FLOPs/base · {r['accuracy']:.1%}",
                        transform=ax.transAxes, va="top", fontsize=9, color=INK)
        ax.set_title(dist)
        ax.set_ylim(0, df["widths"].map(max).max() * 1.45)
        ax.set_xlabel("Conv layer")
        ax.set_xticks(list(layers))
        ax.grid(False, axis="x")
        sns.despine(ax=ax, left=True)
    axes[0][0].set_ylabel("Channels (width)")
    fig.suptitle(f"{title}: layer widths of every trial", x=0.01, ha="left", fontsize=14,
                 fontweight="bold")
    handles = [Line2D([], [], color=INK2, lw=3.2, marker="o", markeredgecolor=SURFACE,
                      label="cheapest reaching target"),
               Line2D([], [], color=INK2, lw=1.4, label="reaches target"),
               Line2D([], [], color=MUTED, lw=1.4, alpha=0.55, label="below target")]
    fig.legend(handles=handles, ncols=3, fontsize=9.5, loc="upper right", bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/sweep.jsonl")
    p.add_argument("--out-dir", default="results/plots")
    p.add_argument("--target", type=float, default=0.93)
    args = p.parse_args(argv)

    style()
    os.makedirs(args.out_dir, exist_ok=True)
    allrows = load(args.results)
    for bps, df in allrows.groupby("bps"):
        pal = palette_for([d for d in list(PALETTE) + sorted(set(df["distribution"]) - set(PALETTE))
                           if d in set(df["distribution"])])
        title = f"{bps} bps"
        for name, fn in [("accuracy_vs_size", fig_overview), ("target_zoom", fig_zoom),
                         ("ranking", fig_ranking), ("layer_widths", fig_widths)]:
            path = os.path.join(args.out_dir, f"{name}_{bps}bps.png")
            fn(df, args.target, pal, title, path)
            print(path)
        best = cheapest_passing(df, args.target).sort_values("flops_per_base")
        print(best[["distribution", "budget", "widths_s", "conv_params", "params",
                    "flops_per_base", "accuracy"]].to_string(index=False))


if __name__ == "__main__":
    main()
