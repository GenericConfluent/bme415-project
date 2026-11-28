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
import copy
import hashlib
import json
import math
import os
import pickle
import socket
import sys
import time

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from basecaller import model as build_model
from basecaller.data import (
    DEFAULT_PLATFORM,
    PAF_ROOT,
    PLATFORMS,
    Chunks,
    chunks_from_alignment,
    load_reads_paf,
    samples_per_base,
    split,
)
from basecaller.crf_torch import default_device
from basecaller.encoder import (
    DISTRIBUTIONS,
    fixed_last_width,
    get_distribution,
    spec_for_budget,
)
from basecaller.train import evaluate, train_on_chunks

# --------------------------------------------------------------------------
# Data preparation (cached per speed)
# --------------------------------------------------------------------------


def prepare(bps: int, args, log=print) -> tuple[Chunks, list, float]:
    """Training chunks, validation reads and samples/base for one speed.

    Both are cached under ``--cache-dir``, so a machine holding only that directory
    (e.g. a remote harness) never needs the raw PAF/BLOW5 data or pyslow5.
    """
    plat = PLATFORMS[args.platform]
    paf_root = args.paf_root or plat["paf_root"]
    cache = os.path.join(args.cache_dir, plat["cache"], f"{bps}bps")
    chunk_path = os.path.join(cache, f"chunks_{args.chunk_len}_paf.npz")
    valid_path = os.path.join(cache, f"valid_{args.n_valid}_{args.max_eval_bases}_paf.pkl")
    reads = None
    if os.path.exists(valid_path):
        with open(valid_path, "rb") as fh:
            valid, spb = pickle.load(fh)
    else:
        reads = load_reads_paf(bps, paf_root, min_bases=500, max_bases=10**9,
                               kmer=plat["kmer"])
        spb = samples_per_base(reads)
        evalable = [r for r in reads if len(r.seq) <= args.max_eval_bases]
        _, valid = split(evalable, args.n_valid, seed=0)
        os.makedirs(cache, exist_ok=True)
        with open(valid_path, "wb") as fh:
            pickle.dump((valid, spb), fh)

    if os.path.exists(chunk_path):
        chunks = Chunks.load(chunk_path)
    else:
        if reads is None:
            reads = load_reads_paf(bps, paf_root, min_bases=500, max_bases=10**9,
                                   kmer=plat["kmer"])
        valid_ids = {r.read_id for r in valid}
        train_reads = [r for r in reads if r.read_id not in valid_ids]
        chunks, info = chunks_from_alignment(train_reads, chunk_len=args.chunk_len)
        chunks.save(chunk_path)
        log(f"[{bps} bps] chunks {info}")
    log(
        f"[{bps} bps] {len(chunks)} train chunks, {len(valid)} validation reads, "
        f"{spb:.2f} samples/base"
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
    if getattr(args, "platform", DEFAULT_PLATFORM) != DEFAULT_PLATFORM:
        cfg["platform"] = args.platform  # absent for R9 so the earlier keys still match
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
    """One trained model, as written to the JSONL file by ``train_seed``.

    Evaluation and training metrics (``evaluate`` / ``train_on_chunks``) are kept as
    extra fields.
    """

    model_config = ConfigDict(extra="allow")

    key: str
    bps: int
    data: str
    distribution: str
    budget: int
    seed: int
    widths: list[int]
    kernel_sizes: list[int]
    strides: list[int]
    state_len: int
    conv_params: int
    params: int
    flops_per_sample: float
    samples_per_base: float
    flops_per_base: float
    time: str


def train_seed(
    bps, dist, budget, seed, chunks, valid, spb, args, results, out_path, progress=None
) -> dict:
    """One trained model: from the cache if this exact (config, seed) was run before.

    ``progress(step, loss)`` is called during training (see ``train_on_chunks``).
    """
    key = trial_key(bps, dist, budget, seed, args)
    if results is not None and key in results:
        return results[key]
    spec = spec_for_budget(
        budget,
        get_distribution(dist, args.layers),
        state_len=args.state_len,
        stride=args.stride,
        kernel=args.kernel,
        fixed_last=fixed_last_width(dist),
    )
    m = build_model(spec)
    tr = train_on_chunks(
        m,
        chunks,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=seed,
        device=args.device,
        progress=progress,
    )
    ev = evaluate(m, valid, device=args.device, min_coverage=args.min_coverage)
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
        host=socket.gethostname(),
        device=args.device,
        time=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )
    if out_path:
        with open(out_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    if results is not None:
        results[key] = row
    del m
    if args.device == "cuda":
        torch.cuda.empty_cache()
    elif args.device == "mps":
        torch.mps.empty_cache()
    return row


def local_trainer(bps, dist, chunks, valid, spb, args, results, out_path):
    """``trainer(budget, seeds) -> rows`` that trains here, one seed after another."""

    def trainer(budget, seeds):
        return [
            train_seed(bps, dist, budget, s, chunks, valid, spb, args, results, out_path)
            for s in seeds
        ]

    return trainer


def measure(dist, budget, trainer, args, log=print) -> dict:
    """Seed-mean accuracy of one budget, sampled until it is distinguishable from the target.

    Train ``--min-seeds`` models, then keep adding one seed at a time while the
    target lies inside the confidence interval mean +/- z * SEM. Stops once the
    target falls outside it (``resolved``), or at ``--max-seeds`` (unresolved: the
    budget's accuracy cannot be told apart from the target at that sample size).

    Seeds are requested from ``trainer`` in batches (the first ``--min-seeds``, then
    ``--seed-batch`` at a time) so several machines can train them at once, but they
    are consumed in seed order and the stopping rule is checked after each one. So
    the result is the same as training one seed at a time; any seeds trained past
    the stopping point are kept in the results file but not used.
    """
    rows, fetched = [], {}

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
        need = len(rows)
        if need not in fetched:
            stop = min(args.max_seeds, max(args.min_seeds, need + args.seed_batch))
            want = list(range(need, stop))
            fetched.update(zip(want, trainer(budget, want)))
        rows.append(fetched[need])
        if len(rows) < args.min_seeds:
            continue
        mean, sem, lo, hi = ci()
        resolved = not (lo <= args.target <= hi)
        if resolved or len(rows) >= args.max_seeds:
            break

    r0 = rows[0]
    verdict = ("above" if mean > args.target else "below") if resolved else "unresolved"
    log(
        f"  {dist:<11} budget {round(budget):>8}  widths {r0['widths']!s:<26} "
        f"params {r0['params']:>8}  FLOPs/base {r0['flops_per_base']:>10.3g}  "
        f"acc {mean:.4f} sem {sem:.4f} ci [{lo:.4f}, {hi:.4f}] n={len(rows):<2} {verdict}"
        f"  cov {np.mean([r['coverage'] for r in rows]):.3f}"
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
def search(dist, trainer, args, log=print) -> dict | None:
    """Binary search (log-space bisection) over the conv parameter budget.

    Each budget's accuracy comes from ``measure``, which only returns once the
    seed-mean is distinguishable from the target (or at ``--max-seeds``), so the
    pass/fail decision and the termination check below are made on a settled mean.

    1. Bracket from ``--min-budget``: multiply by ``--growth`` until a budget passes,
       or, if the first one already passes, divide until one fails.
    2. Bisect the bracket at the geometric mean.

    Stops when a budget's mean lands within ``--tol`` of the target (``converged``).
    With ``--bracket``, that check is skipped until a failing and a passing budget
    have both been found, so the result never comes from one side of the target only.
    Widths are integers, so that may never happen; bisection also stops when the
    midpoint gives the same widths as an end of the bracket, or after
    ``--max-refine`` steps. The result is then the smallest passing budget.
    """

    def run(budget):
        return measure(dist, budget, trainer, args, log)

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
            fixed_last=fixed_last_width(dist),
        )
        return tuple(spec.widths)

    def done(row, converged):
        return {**row, "converged": converged, "bracket": [lo, hi]}

    # 1. bracket
    lo, hi, hi_row = None, None, None
    budget = args.min_budget
    # may a bracketing step end the search? (--interpolate never stops on --tol)
    early = not (args.bracket or args.interpolate)
    row = run(budget)
    if early and within(row):
        return done(row, True)
    if passes(row):
        hi, hi_row = budget, row
        while lo is None:
            down = budget / args.growth
            if widths(down) == widths(budget):
                log(f"  {dist}: passes even at the smallest model ({round(budget)})")
                return done(hi_row, False)
            budget = down
            row = run(budget)
            if early and within(row):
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
                log(f"  {dist}: target {args.target} not reached by budget {args.max_budget}")
                return None
            row = run(budget)
            if early and within(row):
                return done(row, True)
            if passes(row):
                hi, hi_row = budget, row
            else:
                lo = budget

    if args.interpolate:
        return straddle_and_interpolate(dist, lo, hi, hi_row, run, widths, trainer, args, log)

    # 2. bisect
    for _ in range(args.max_refine):
        mid = math.sqrt(lo * hi)
        if widths(mid) in (widths(lo), widths(hi)):
            log(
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
        log(f"  {dist}: tolerance {args.tol} not reached in {args.max_refine} refine steps")
    return done(hi_row, False)


def straddle_and_interpolate(dist, lo, hi, hi_row, run, widths, trainer, args, log):
    """``--interpolate``: find the compute at which accuracy crosses the target.

    1. Bisect (on ``measure``'s settled means) until ``lo`` and ``hi`` are adjacent
       models, i.e. no budget between them gives different widths.
    2. Re-measure both with all ``--max-seeds`` seeds. If they still straddle the
       target, interpolate between them (``interpolate``). If noise put the
       crossing elsewhere (``lo`` passes, or ``hi`` fails, at full seeds), step the
       bracket one ``--growth`` past it and go back to 1.
    """
    full_args = copy.copy(args)
    full_args.min_seeds = args.max_seeds

    def full(budget):
        return measure(dist, budget, trainer, full_args, log)

    for _ in range(args.max_refine):
        for _ in range(args.max_refine):  # 1. bisect to adjacent models
            mid = math.sqrt(lo * hi)
            if widths(mid) in (widths(lo), widths(hi)):
                break
            if run(mid)["accuracy"] >= args.target:
                hi = mid
            else:
                lo = mid
        lo_row, hi_row = full(lo), full(hi)  # 2. settle both ends
        if lo_row["accuracy"] >= args.target:
            log(f"  {dist}: lower end {round(lo)} passes at {args.max_seeds} seeds; "
                "moving the bracket down")
            down = lo / args.growth
            if widths(down) == widths(lo):
                log(f"  {dist}: passes even at the smallest model ({round(lo)})")
                return {**lo_row, "converged": False, "bracket": [None, lo]}
            lo, hi = down, lo
            continue
        if hi_row["accuracy"] < args.target:
            log(f"  {dist}: upper end {round(hi)} fails at {args.max_seeds} seeds; "
                "moving the bracket up")
            lo, hi = hi, hi * args.growth
            if hi > args.max_budget:
                log(f"  {dist}: target {args.target} not reached by budget {args.max_budget}")
                return None
            continue
        res = interpolate(lo_row, hi_row, args.target)
        log(f"  {dist}: target {args.target} crossed between budgets {round(lo)} "
            f"({lo_row['accuracy']:.4f}) and {round(hi)} ({hi_row['accuracy']:.4f}): "
            f"FLOPs/base {res['flops_per_base']:.4g} "
            f"[95% {res['flops_per_base_ci'][0]:.4g}, {res['flops_per_base_ci'][1]:.4g}]")
        return {**res, "bracket": [lo, hi]}
    log(f"  {dist}: no stable straddling pair in {args.max_refine} rounds")
    return None


INTERP_KEYS = ("budget", "conv_params", "params", "flops_per_sample", "flops_per_base")


def interpolate(lo_row: dict, hi_row: dict, target: float, n_boot: int = 20000) -> dict:
    """Compute at which seed-mean accuracy reaches ``target``, between two adjacent models.

    Accuracy is taken as linear in log compute between the two measured models,
    so each size in ``INTERP_KEYS`` is interpolated geometrically:
    ``x* = x_lo * (x_hi / x_lo) ** f`` with ``f = (target - acc_lo) / (acc_hi - acc_lo)``.
    The 95% interval comes from a parametric bootstrap that redraws both means from
    normal(mean, sem). Draws that no longer straddle the target pin ``f`` to the
    nearer end (0 or 1), so the interval never leaves the bracket.
    """
    a0, a1 = lo_row["accuracy"], hi_row["accuracy"]
    s0, s1 = lo_row["accuracy_sem"], hi_row["accuracy_sem"]

    def frac(x0, x1):
        x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            f = (target - x0) / (x1 - x0)
        f = np.where(x1 > x0, f, np.where(x0 >= target, 0.0, 1.0))
        return np.clip(f, 0.0, 1.0)

    f = float(frac(a0, a1))
    rng = np.random.default_rng(0)
    fb = frac(rng.normal(a0, s0, n_boot), rng.normal(a1, s1, n_boot))
    out = {k: v for k, v in hi_row.items() if k not in ("ci",)}
    for k in INTERP_KEYS:
        x0, x1 = float(lo_row[k]), float(hi_row[k])
        out[k] = x0 * (x1 / x0) ** f
        lo_q, hi_q = np.quantile(x0 * (x1 / x0) ** fb, [0.025, 0.975])
        out[f"{k}_ci"] = [float(lo_q), float(hi_q)]
    out.update(
        accuracy=target,
        accuracy_sem=None,
        interpolated=True,
        interp_frac=f,
        converged=True,
        verdict="interpolated",
        n_seeds=lo_row["n_seeds"] + hi_row["n_seeds"],
        lo={k: lo_row[k] for k in ("budget", "widths", "accuracy", "accuracy_sem",
                                   "n_seeds", "flops_per_base")},
        hi={k: hi_row[k] for k in ("budget", "widths", "accuracy", "accuracy_sem",
                                   "n_seeds", "flops_per_base")},
    )
    return out


def build_parser() -> argparse.ArgumentParser:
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
        "--bracket",
        action="store_true",
        help="only accept a budget within --tol once the target is bracketed on both sides",
    )
    p.add_argument(
        "--interpolate",
        action="store_true",
        help="ignore --tol: bisect to two adjacent models that straddle the target, "
        "measure both with --max-seeds seeds and interpolate the compute at the target",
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
    p.add_argument("--platform", default=DEFAULT_PLATFORM, choices=sorted(PLATFORMS),
                   help="simulated sequencing platform (squigulator profile) of the data")
    p.add_argument("--paf-root", default=None, help="raw data directory (default: the platform's)")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--out", default="results/sweep.jsonl")
    p.add_argument(
        "--device",
        default=None,
        help="torch device for training/eval (default: cuda, else mps, else cpu)",
    )
    p.add_argument(
        "--seed-batch",
        type=int,
        default=1,
        help="seeds requested at once after the first --min-seeds (for parallel workers)",
    )
    return p


def parse_args(argv=None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.device is None:
        args.device = default_device()
    return args


def main(argv=None):
    args = parse_args(argv)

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
            trainer = local_trainer(bps, dist, chunks, valid, spb, args, results, args.out)
            best = search(dist, trainer, args)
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
