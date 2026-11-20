# CITE: AI
"""Find the minimum compute (forward FLOPs per base) needed to reach a target accuracy.

For each layer distribution, the parameter budget grows geometrically until a
model trained under a fixed protocol reaches ``--target`` read identity. Then
the bracket between the last failing and first passing budget is bisected in
log space. Every trained model is appended to a JSONL file. Rerunning with the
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

from basecaller import model as build_model
from basecaller import model_for_budget
from basecaller.data import (
    DATA_ROOT,
    PAF_ROOT,
    Chunks,
    build_chunks,
    chunks_from_alignment,
    load_reads,
    load_reads_paf,
    samples_per_base,
    split,
)
from basecaller.encoder import DISTRIBUTIONS, get_distribution, spec_for_budget
from basecaller.train import bootstrap, evaluate, train_on_chunks

# --------------------------------------------------------------------------
# Data preparation (cached per speed)
# --------------------------------------------------------------------------


def prepare(bps: int, args) -> tuple[Chunks, list, float]:
    if args.data == "paf":
        reads = load_reads_paf(bps, args.paf_root, min_bases=500, max_bases=10**9)
    else:
        reads = load_reads(bps, args.data_root, min_bases=500, max_bases=10**9)
    spb = samples_per_base(reads)
    evalable = [r for r in reads if len(r.seq) <= args.max_eval_bases]
    _, valid = split(evalable, args.n_valid, seed=0)
    valid_ids = {r.read_id for r in valid}
    train_reads = [r for r in reads if r.read_id not in valid_ids]

    cache = os.path.join(args.cache_dir, f"{bps}bps")
    chunk_path = os.path.join(
        cache, f"chunks_{args.chunk_len}{'_paf' if args.data == 'paf' else ''}.npz"
    )
    if os.path.exists(chunk_path):
        chunks = Chunks.load(chunk_path)
    elif args.data == "paf":
        chunks, info = chunks_from_alignment(train_reads, chunk_len=args.chunk_len)
        chunks.save(chunk_path)
        print(f"[{bps} bps] chunks {info}", flush=True)
    else:
        boot_path = os.path.join(cache, "bootstrap.pt")
        boot = model_for_budget(
            300_000, get_distribution("uniform", 5), state_len=args.state_len
        )
        if os.path.exists(boot_path):
            boot.load_state_dict(torch.load(boot_path))
        else:
            print(
                f"[{bps} bps] training bootstrap labeller on whole reads ...",
                flush=True,
            )
            info = bootstrap(boot, [r for r in train_reads if len(r.seq) <= 4000])
            ev = evaluate(boot, valid)
            print(f"[{bps} bps] bootstrap {info['stage2']} valid {ev}", flush=True)
            if ev["accuracy"] < 0.5:
                raise RuntimeError(
                    f"[{bps} bps] bootstrap labeller failed to train (stuck on CTC plateau?)"
                )
            os.makedirs(cache, exist_ok=True)
            torch.save(boot.state_dict(), boot_path)
        chunks, info = build_chunks(train_reads, boot, chunk_len=args.chunk_len)
        chunks.save(chunk_path)
        print(f"[{bps} bps] chunks {info}", flush=True)
        del boot
        torch.cuda.empty_cache()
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
    # only keyed when non-default, so trials from the original sweep still match
    if args.data != "pod5":
        cfg["data"] = args.data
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


def run_trial(bps, dist, budget, chunks, valid, spb, args, results, out_path) -> dict:
    rows = []
    for seed in range(args.seeds):
        key = trial_key(bps, dist, budget, seed, args)
        if key in results:
            rows.append(results[key])
            continue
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
            data=args.data,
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
        rows.append(row)
        del m
        torch.cuda.empty_cache()
    acc = float(np.mean([r["accuracy"] for r in rows]))
    r0 = rows[0]
    print(
        f"  {dist:<11} budget {round(budget):>8}  widths {r0['widths']!s:<26} "
        f"params {r0['params']:>8}  FLOPs/base {r0['flops_per_base']:>10.3g}  acc {acc:.4f}"
        f"  cov {r0.get('coverage', float('nan')):.3f}",
        flush=True,
    )
    return {**r0, "accuracy": acc}


# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------


def search(bps, dist, chunks, valid, spb, args, results, out_path) -> dict | None:
    """Smallest budget reaching the target, assuming accuracy rises with budget."""
    lo, hi, hi_row = None, None, None
    budget = args.min_budget
    while budget <= args.max_budget:
        row = run_trial(bps, dist, budget, chunks, valid, spb, args, results, out_path)
        if row["accuracy"] >= args.target:
            hi, hi_row = budget, row
            break
        lo = budget
        budget *= args.growth
    if hi is None:
        print(f"  {dist}: target {args.target} not reached by budget {args.max_budget}")
        return None
    if lo is not None:
        for _ in range(args.refine):
            mid = math.sqrt(lo * hi)
            if hi / lo < 1.05:
                break
            row = run_trial(bps, dist, mid, chunks, valid, spb, args, results, out_path)
            if row["accuracy"] >= args.target:
                hi, hi_row = mid, row
            else:
                lo = mid
    return hi_row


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
        "--refine",
        type=int,
        default=3,
        help="log-space bisection steps after bracketing",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=3000,
        help="training steps per trial (fixed protocol)",
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seeds", type=int, default=1, help="seeds averaged per budget")
    p.add_argument("--chunk-len", type=int, default=4000)
    p.add_argument("--n-valid", type=int, default=40)
    p.add_argument("--max-eval-bases", type=int, default=8000)
    p.add_argument(
        "--min-coverage",
        type=float,
        default=0.0,
        help="a validation read scores 0 unless its alignment covers this fraction of it",
    )
    p.add_argument("--data-root", default=DATA_ROOT)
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
        f"\nMinimum compute to reach {args.target:.3f} identity "
        f"({args.steps} steps x {args.batch_size} chunks, {args.seeds} seed(s))"
    )
    print(
        f"{'bps':>5}  {'distribution':<12} {'conv params':>11} {'params':>9} {'FLOPs/base':>11} "
        f"{'accuracy':>8}  widths"
    )
    for bps, dist, best in summary:
        if best is None:
            print(f"{bps:>5}  {dist:<12} {'not reached':>11}")
        else:
            print(
                f"{bps:>5}  {dist:<12} {best['conv_params']:>11} {best['params']:>9} "
                f"{best['flops_per_base']:>11.4g} {best['accuracy']:>8.4f}  {best['widths']}"
            )
    return summary


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
