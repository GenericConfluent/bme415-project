# CITE: AI
"""Training and evaluation for SeqdistModel basecallers."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from basecaller.data import Chunks, Read, collate, make_batches


def _cosine_schedule(opt, total_steps: int, warmup: int):
    return torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / (warmup + 1)
            if s < warmup
            else 0.5
            * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))
        ),
    )


def _step(model, opt, sched, x, y, lens) -> float:
    scores = model(x)
    loss = model.loss(scores, y, lens, loss_clip=10.0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    opt.step()
    sched.step()
    return loss.item()


def train_on_reads(
    model,
    train_reads: list[Read],
    *,
    epochs: float = 3.0,
    lr: float = 2e-3,
    max_cells: float = 4e7,
    seed: int = 0,
    device: str = "cuda",
    log_every: int = 0,
) -> dict:
    """Whole-read CTC-CRF training (no alignment needed). Used to bootstrap chunk labels.

    From scratch on long reads, the loss sits on a plateau (~ln 4/base, all-blank calls)
    for thousands of steps. Train on short reads first (see ``bootstrap``).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    batches_per_epoch = len(make_batches(train_reads, max_cells, model.stride, rng))
    total_steps = max(1, int(round(epochs * batches_per_epoch)))
    sched = _cosine_schedule(opt, total_steps, min(100, total_steps // 10))

    step, losses, t0 = 0, [], time.time()
    while step < total_steps:
        for batch in make_batches(train_reads, max_cells, model.stride, rng):
            if step >= total_steps:
                break
            losses.append(
                _step(model, opt, sched, *collate(batch, model.stride, device))
            )
            step += 1
            if log_every and step % log_every == 0:
                print(
                    f"    step {step}/{total_steps} loss {np.mean(losses[-log_every:]):.4f}",
                    flush=True,
                )
    return {
        "steps": total_steps,
        "final_loss": float(np.mean(losses[-50:])),
        "train_s": time.time() - t0,
    }


def bootstrap(
    model,
    train_reads: list[Read],
    *,
    short_bases: int = 1500,
    seed: int = 0,
    device: str = "cuda",
    log_every: int = 0,
) -> dict:
    """Curriculum: many epochs on short reads to get past the CTC plateau, then all reads."""
    short = [r for r in train_reads if len(r.seq) <= short_bases]
    a = train_on_reads(
        model, short, epochs=60, lr=2e-3, seed=seed, device=device, log_every=log_every
    )
    b = train_on_reads(
        model,
        train_reads,
        epochs=10,
        lr=1e-3,
        seed=seed,
        device=device,
        log_every=log_every,
    )
    return {"short_reads": len(short), "stage1": a, "stage2": b}


def train_on_chunks(
    model,
    chunks: Chunks,
    *,
    steps: int = 3000,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cuda",
    log_every: int = 0,
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = _cosine_schedule(opt, steps, min(200, steps // 10))

    signal = torch.from_numpy(chunks.signal)
    targets = torch.from_numpy(chunks.targets)
    lengths = torch.from_numpy(chunks.lengths)
    losses, t0, perm, pos = [], time.time(), rng.permutation(len(chunks)), 0
    for step in range(steps):
        if pos + batch_size > len(perm):
            perm, pos = rng.permutation(len(chunks)), 0
        idx = torch.from_numpy(perm[pos : pos + batch_size])
        pos += batch_size
        lens = lengths[idx]
        x = signal[idx][:, None].to(device, non_blocking=True)
        y = targets[idx][:, : int(lens.max())].to(device, non_blocking=True)
        losses.append(_step(model, opt, sched, x, y, lens.to(device)))
        if log_every and (step + 1) % log_every == 0:
            print(
                f"    step {step + 1}/{steps} loss {np.mean(losses[-log_every:]):.4f}",
                flush=True,
            )
    return {
        "steps": steps,
        "final_loss": float(np.mean(losses[-100:])),
        "train_s": time.time() - t0,
    }


@torch.no_grad()
def basecall(model, read: Read, device: str = "cuda") -> str:
    model.eval()
    x = torch.from_numpy(read.signal)[None, None].to(device)
    scores = model(x)
    with torch.enable_grad():  # koi computes posteriors via autograd
        return model.decode_batch(scores.float())[0]


def identity_and_coverage(ref: str, seq: str) -> tuple[float, float]:
    """bonito.util.accuracy (local alignment, matches / alignment columns) plus the
    fraction of the reference the alignment spans."""
    import re
    from collections import defaultdict

    import parasail
    from bonito.util import parasail_to_sam, split_cigar

    if not seq:
        return 0.0, 0.0
    aln = parasail.sw_trace_striped_32(seq, ref, 8, 4, parasail.dnafull)
    coverage = (len(aln.traceback.ref) - aln.traceback.ref.count("-")) / len(
        ref
    )  # skip gap columns
    _, cigar = parasail_to_sam(aln, seq)
    counts = defaultdict(int)
    for n, op in re.findall(split_cigar, cigar):
        counts[op] += int(n)
    cols = counts["="] + counts["I"] + counts["X"] + counts["D"]
    return (counts["="] / cols if cols else 0.0), coverage


def evaluate(
    model, reads: list[Read], device: str = "cuda", min_coverage: float = 0.0
) -> dict:
    """Mean per-read identity (matches / alignment columns), the bonito definition.

    The alignment is local, so a model that calls only a short stretch of a read can
    still score high. A read whose alignment covers less than ``min_coverage`` of the
    truth scores 0, as does an empty call.
    """
    accs, covs = [], []
    for r in reads:
        acc, cov = identity_and_coverage(r.seq, basecall(model, r, device))
        accs.append(acc if cov >= min_coverage else 0.0)
        covs.append(cov)
    accs, covs = np.array(accs), np.array(covs)
    return {
        "accuracy": float(accs.mean()),
        "accuracy_median": float(np.median(accs)),
        "coverage": float(covs.mean()),
        "min_coverage": min_coverage,
    }
