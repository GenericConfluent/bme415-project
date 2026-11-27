# NOTE: Not clanker :)
"""
Process the jsonl files into a more digestible csv table results for inclusion
in the paper.
"""

import argparse
import csv
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def input_file(arg: str) -> Path:
    """
    Enforces invariants on the input file.
    """
    path = Path(arg)

    if not path.is_file():
        raise argparse.ArgumentTypeError(f"Input file `{path}` not found")

    return path


def output_file(arg: str) -> Path:
    """
    Enforces invariants on the output file.
    """
    path = Path(arg)

    if path.is_dir():
        raise argparse.ArgumentTypeError("Cannot output to directory")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise argparse.ArgumentTypeError(f"Failed to create parents for `{path}`")

    return path


def iter_jsonl(path: Path):
    """
    Line by line iteration over each json object in the jsonl file.
    """
    with open(path) as file:
        for line in file:
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    print("Failed to read line: ", line)


def dedupe(datapoints):
    """
    Remove duplicate training entries from harnesses reporting a job again
    after startup or such.
    """
    return list({d["key"]: d for d in datapoints}.values())


def organize_datapoints(data):
    """
    Gather the disparate model reports by bps and budget for a single
    datapoints.
    """

    groups = defaultdict(list)
    for datum in data:
        groups[(datum["bps"], datum["budget"])].append(datum)

    structured = {}
    for (bps, budget), grouped_data in groups.items():
        accs = [d["accuracy"] for d in grouped_data]
        covs = [d["coverage"] for d in grouped_data]
        seeds = len(accs)
        structured[(bps, budget)] = {
            "bps": bps,
            "budget": budget,
            "seeds": seeds,
            "accuracy": statistics.mean(accs),
            "min_coverage": min(covs),
            "max_coverage": max(covs),
            "stderr": statistics.stdev(accs) / math.sqrt(seeds) if seeds > 1 else None,
            "samples_per_base": grouped_data[0]["samples_per_base"],
            "flops_per_sample": grouped_data[0]["flops_per_sample"],
        }
    return structured


def bracket(configs, target):
    """
    Extract the two models straddling the target accuracy for interpolation.
    Note that we assume structured is sorted ascending by budget.
    """
    for lo, hi in itertools.pairwise(configs):
        if lo["accuracy"] < target <= hi["accuracy"]:
            return lo, hi
    return None


def lerp(lo, hi, target, key):
    ratio = (target - lo["accuracy"]) / (hi["accuracy"] - lo["accuracy"])
    return lo[key] + ratio * (hi[key] - lo[key])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_jsonl", type=input_file)
    p.add_argument("output_csv", type=output_file)
    p.add_argument("distr", type=str, default="linear_neg")
    p.add_argument("acc", type=float, default="0.93")
    argv = p.parse_args()

    data = [
        d
        for d in dedupe(iter_jsonl(argv.input_jsonl))
        if d["distribution"] == argv.distr
    ]

    by_bps = defaultdict(list)
    for config in organize_datapoints(data).values():
        by_bps[config["bps"]].append(config)

    summary = []
    for bps in sorted(by_bps):
        configs = sorted(
            (c for c in by_bps[bps] if c["seeds"] == 12),
            key=lambda config: config["budget"],
        )
        bounds = bracket(configs, argv.acc)
        if bounds is None:
            print(f"WARN: no bracket for {bps} bps arround acc {argv.acc}, will skip.")
            continue
        lo, hi = bounds
        spb = lo["samples_per_base"]
        fps = lerp(lo, hi, argv.acc, "flops_per_sample")

        summary.append(
            {
                "bps": bps,
                "target": argv.acc,
                "samples_per_base": spb,
                "flops_per_sample": fps,
                "flops_per_base": fps * spb,
                **{
                    f"{side}_{field}": config[field]
                    for side, config in (("lo", lo), ("hi", hi))
                    for field in ("budget", "accuracy", "stderr", "seeds")
                },
                **{
                    f"{side}_{field}": config[field]
                    for side, config in (("lo", lo), ("hi", hi))
                    for field in ("min_coverage", "max_coverage")
                },
            }
        )

    with open(argv.output_csv, "w") as file:
        w = csv.DictWriter(file, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
