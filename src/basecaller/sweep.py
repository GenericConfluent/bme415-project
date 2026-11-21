# CITE: AI
"""Find the minimum compute (forward FLOPs per base) needed to reach a target accuracy.

For each layer distribution, the parameter budget grows geometrically until a
model trained under a fixed protocol reaches ``--target`` read identity. Then
the bracket between the last failing and first passing budget is bisected in
log space. Each budget trains seeds until its mean accuracy is distinguishable
from the target (95% CI). Every trained model is appended to a JSONL file. Rerunning with the
same settings reuses those results, so a sweep can be stopped and resumed.

    uv run python -m basecaller.sweep --bps 400 --target 0.93
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from pydantic import BaseModel

from basecaller import model as build_model
from basecaller.data import (
    PAF_ROOT,
    Chunks,
    chunks_from_alignment,
    load_reads_paf,
    samples_per_base,
    split,
)
from basecaller.encoder import DISTRIBUTIONS, get_distribution, spec_for_budget
from basecaller.train import evaluate, train_on_chunks

# --------------------------------------------------------------------------
# Data preparation (cached per speed)
# --------------------------------------------------------------------------


def prepare(bps: int, args) -> tuple[Chunks, list, float]:
    reads = load_reads_paf(bps, args.paf_root, min_bases=500, max_bases=10**9)
    spb = samples_per_base(reads)
    evalable = [r for r in reads if len(r.seq) <= args.max_eval_bases]
    _, valid = split(evalable, args.n_valid, seed=0)
    valid_ids = {r.read_id for r in valid}
    train_reads = [r for r in reads if r.read_id not in valid_ids]

    cache = os.path.join(args.cache_dir, f"{bps}bps")
    chunk_path = os.path.join(cache, f"chunks_{args.chunk_len}_paf.npz")
    if os.path.exists(chunk_path):
        chunks = Chunks.load(chunk_path)
    else:
        # Must have PAF
        chunks, info = chunks_from_alignment(train_reads, chunk_len=args.chunk_len)
        chunks.save(chunk_path)
        print(f"[{bps} bps] chunks {info}", flush=True)
    print(
        f"[{bps} bps] {len(chunks)} train chunks, {len(valid)} validation reads, "
        f"{spb:.2f} samples/base",
        flush=True,
    )
    return chunks, valid, spb


# --------------------------------------------------------------------------
# One trial
# --------------------------------------------------------------------------
def trial_key(bps, dist, budget, seed, args) -> str:
    cfg = dict(
        bps=bps,
        dist=dist,
        budget=round(budget),
        seed=seed,
        layers=args.layers,
        state_len=args.state_len,
        stride=args.stride,
        kernel=args.kernel,
        steps=args.steps,
        batch=args.batch_size,
        lr=args.lr,
        chunk_len=args.chunk_len,
    )
    # labels from squigulator's PAF dwells (the bootstrap-labelled pod5 data is gone)
    cfg["data"] = "paf"
    if args.min_coverage:
        cfg["min_coverage"] = args.min_coverage
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def load_results(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["key"]] = r
    return out


class Datum(BaseModel):
    key: str
    bps: int
    distribution: List[float]
    budget: int
    seed=seed,
    widths=list(spec.widths),
    kernel_sizes=list(spec.kernel_sizes),
    strides=list(spec.strides),
    state_len: int
    conv_params: int
    params: int
    flops_per_sample: float
    samples_per_base: float
    flops_per_base: float
    **ev,
    **tr,
    time: str


def train_seed(
    bps, dist, budget, seed, chunks, valid, spb, args, results, out_path
) -> dict:
    """One trained model: from the cache if this exact (config, seed) was run before."""
    key = trial_key(bps, dist, budget, seed, args)
    if key in results:
        return results[key]
    spec = spec_for_budget(
        budget,
        get_distribution(dist, args.layers),
        state_len=args.state_len,
        stride=args.stride,
        kernel=args.kernel,
    )
    m = build_model(spec)
    tr = train_on_chunks(
        m,
        chunks,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=seed,
    )
    ev = evaluate(m, valid, min_coverage=args.min_coverage)
    row = dict(
        key=key,
        bps=bps,
        data="paf",
        distribution=dist,
        budget=round(budget),
        seed=seed,
        widths=list(spec.widths),
        kernel_sizes=list(spec.kernel_sizes),
        strides=list(spec.strides),
        state_len=spec.state_len,
        conv_params=spec.conv_params(),
        params=spec.params(),
        flops_per_sample=spec.flops_per_sample(),
        samples_per_base=spb,
        flops_per_base=spec.flops_per_base(spb),
        **ev,
        **tr,
        time=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    with open(out_path, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    results[key] = row
    del m
    torch.cuda.empty_cache()
    return row


def measure(bps, dist, budget, chunks, valid, spb, args, results, out_path) -> dict:
    """Seed-mean accuracy of one budget, sampled until it is distinguishable from the target.

    Train ``--min-seeds`` models, then keep adding one seed at a time while the
    target lies inside the confidence interval mean +/- z * SEM. Stops once the
    target falls outside it (``resolved``), or at ``--max-seeds`` (unresolved: the
    budget's accuracy cannot be told apart from the target at that sample size).
    """
    rows = []

    def ci():
        accs = np.array([r["accuracy"] for r in rows])
        mean = float(accs.mean())
        sem = (
            float(accs.std(ddof=1) / math.sqrt(len(accs)))
            if len(accs) > 1
            else math.inf
        )
        return mean, sem, mean - args.z * sem, mean + args.z * sem

    while True:
        rows.append(
            train_seed(
                bps,
                dist,
                budget,
                len(rows),
                chunks,
                valid,
                spb,
                args,
                results,
                out_path,
            )
        )
        if len(rows) < args.min_seeds:
            continue
        mean, sem, lo, hi = ci()
        resolved = not (lo <= args.target <= hi)
        if resolved or len(rows) >= args.max_seeds:
            break

    r0 = rows[0]
    verdict = ("above" if mean > args.target else "below") if resolved else "unresolved"
    print(
        f"  {dist:<11} budget {round(budget):>8}  widths {r0['widths']!s:<26} "
        f"params {r0['params']:>8}  FLOPs/base {r0['flops_per_base']:>10.3g}  "
        f"acc {mean:.4f} sem {sem:.4f} ci [{lo:.4f}, {hi:.4f}] n={len(rows):<2} {verdict}"
        f"  cov {np.mean([r['coverage'] for r in rows]):.3f}",
        flush=True,
    )
    return {
        **r0,
        "accuracy": mean,
        "accuracy_sem": sem,
        "ci": [lo, hi],
        "n_seeds": len(rows),
        "verdict": verdict,
    }


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


# NOTE: Binary search here is very speed critical.
# Testing the accuracy for a particular budget-speed tuple is expensive.
def search(bps, dist, chunks, valid, spb, args, results, out_path) -> dict | None:
    """Binary search (log-space bisection) over the conv parameter budget.

    Each budget's accuracy comes from ``measure``, which only returns once the
    seed-mean is distinguishable from the target (or at ``--max-seeds``), so the
    pass/fail decision and the termination check below are made on a settled mean.

    1. Bracket from ``--min-budget``: multiply by ``--growth`` until a budget passes,
       or, if the first one already passes, divide until one fails.
    2. Bisect the bracket at the geometric mean.

    Stops when a budget's mean lands within ``--tol`` of the target (``converged``).
    Widths are integers, so that may never happen; bisection also stops when the
    midpoint gives the same widths as an end of the bracket, or after
    ``--max-refine`` steps. The result is then the smallest passing budget.
    """

    def run(budget):
        return measure(bps, dist, budget, chunks, valid, spb, args, results, out_path)

    def within(row):
        return abs(row["accuracy"] - args.target) <= args.tol

    def passes(row):
        return row["accuracy"] >= args.target

    def widths(budget):
        spec = spec_for_budget(
            budget,
            get_distribution(dist, args.layers),
            state_len=args.state_len,
            stride=args.stride,
            kernel=args.kernel,
        )
        return tuple(spec.widths)

    def done(row, converged):
        return {**row, "converged": converged, "bracket": [lo, hi]}

    # 1. bracket
    lo, hi, hi_row = None, None, None
    budget = args.min_budget
    row = run(budget)
    if within(row):
        return done(row, True)
    if passes(row):
        hi, hi_row = budget, row
        while lo is None:
            down = budget / args.growth
            if widths(down) == widths(budget):
                print(f"  {dist}: passes even at the smallest model ({round(budget)})")
                return done(hi_row, False)
            budget = down
            row = run(budget)
            if within(row):
                return done(row, True)
            if passes(row):
                hi, hi_row = budget, row
            else:
                lo = budget
    else:
        lo = budget
        while hi is None:
            budget *= args.growth
            if budget > args.max_budget:
                print(
                    f"  {dist}: target {args.target} not reached by budget {args.max_budget}"
                )
                return None
            row = run(budget)
            if within(row):
                return done(row, True)
            if passes(row):
                hi, hi_row = budget, row
            else:
                lo = budget

    # 2. bisect
    for _ in range(args.max_refine):
        mid = math.sqrt(lo * hi)
        if widths(mid) in (widths(lo), widths(hi)):
            print(
                f"  {dist}: no distinct model left between budgets "
                f"{round(lo)} and {round(hi)}; tolerance {args.tol} not reached"
            )
            break
        row = run(mid)
        if within(row):
            return done(row, True)
        if passes(row):
            hi, hi_row = mid, row
        else:
            lo = mid
    else:
        print(
            f"  {dist}: tolerance {args.tol} not reached in {args.max_refine} refine steps"
        )
    return done(hi_row, False)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--bps",
        type=int,
        nargs="+",
        default=[400],
        help="translocation speed(s) to sweep",
    )
    p.add_argument(
        "--target", type=float, default=0.93, help="target mean read identity (0-1)"
    )
    p.add_argument(
        "--distributions",
        nargs="+",
        default=["normal", "linear_pos", "linear_neg"],
        choices=sorted(DISTRIBUTIONS),
    )
    p.add_argument("--layers", type=int, default=5)
    p.add_argument("--state-len", type=int, default=5)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--kernel", type=int, default=9)
    p.add_argument(
        "--min-budget",
        type=float,
        default=2_000,
        help="conv params to start the search at",
    )
    p.add_argument("--max-budget", type=float, default=2_000_000)
    p.add_argument(
        "--growth", type=float, default=2.0, help="geometric step of the coarse search"
    )
    p.add_argument(
        "--tol",
        type=float,
        default=0.0001,
        help="stop when seed-mean accuracy is within this of --target (0.0001 = 0.01 pp)",
    )
    p.add_argument(
        "--max-refine",
        type=int,
        default=20,
        help="cap on log-space bisection steps after bracketing",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=3000,
        help="training steps per trial (fixed protocol)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)

    # NOTE: After our initial round of results we had problems
    # with the amount of error in the accuracy readings in earlier runs.
    # Seeds are now added per budget until the mean is distinguishable from the target.
    p.add_argument(
        "--min-seeds",
        type=int,
        default=3,
        help="models trained per budget before the CI test",
    )
    p.add_argument(
        "--max-seeds",
        type=int,
        default=12,
        help="stop adding seeds here even if the CI still contains the target",
    )
    p.add_argument(
        "--z", type=float, default=1.96, help="CI half-width in SEMs (1.96 = 95%%)"
    )
    p.add_argument("--chunk-len", type=int, default=4000)
    p.add_argument("--n-valid", type=int, default=40)
    p.add_argument("--max-eval-bases", type=int, default=8000)
    p.add_argument(
        "--min-coverage",
        type=float,
        default=0.0,
        help="a validation read scores 0 unless its alignment covers this fraction of it",
    )
    p.add_argument("--paf-root", default=PAF_ROOT)
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--out", default="results/sweep.jsonl")
    args = p.parse_args(argv)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results = load_results(args.out)
    summary = []
    for bps in args.bps:
        chunks, valid, spb = prepare(bps, args)
        for dist in args.distributions:
            print(
                f"[{bps} bps] searching '{dist}' for accuracy >= {args.target}",
                flush=True,
            )
            best = search(bps, dist, chunks, valid, spb, args, results, args.out)
            summary.append((bps, dist, best))

    print(
        f"\nCompute to reach {args.target:.4f} ± {args.tol} identity "
        f"({args.steps} steps x {args.batch_size} chunks, {args.min_seeds}-{args.max_seeds} seeds "
        f"per budget, CI z={args.z})"
    )
    print(
        f"{'bps':>5}  {'distribution':<12} {'conv params':>11} {'params':>9} {'FLOPs/base':>11} "
        f"{'accuracy':>8} {'sem':>7} {'n':>3}  widths"
    )
    for bps, dist, best in summary:
        if best is None:
            print(f"{bps:>5}  {dist:<12} {'not reached':>11}")
        else:
            print(
                f"{bps:>5}  {dist:<12} {best['conv_params']:>11} {best['params']:>9} "
                f"{best['flops_per_base']:>11.4g} {best['accuracy']:>8.4f} {best['accuracy_sem']:>7.4f} "
                f"{best['n_seeds']:>3}  {best['widths']}"
                f"{'' if best['converged'] else '  (outside tolerance)'}"
            )
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
