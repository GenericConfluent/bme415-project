# CITE: AI
"""Pure-PyTorch versions of the koi CTC-CRF kernels that bonito's ``CTC_CRF`` calls.

koi (ONT's CUDA kernels) only ships Linux x86_64 + CUDA wheels, and
``bonito.crf.model`` imports it unconditionally. These functions reproduce the same
maths with ordinary tensor ops, so training and decoding also run on CPU and on
Apple's MPS backend. ``install()`` wires them into bonito:

* If koi is not installed, a stand-in ``koi`` package is put in ``sys.modules``
  before bonito is imported, so ``import bonito.crf.model`` succeeds.
* The functions bonito imported from koi are replaced by dispatchers that use koi
  for CUDA tensors (when koi is available) and these implementations otherwise.

Only the pieces SeqdistModel needs for ``loss`` and ``decode_batch`` are covered:
``logZ_cu`` (simple lattice, used by ``ctc_loss``), ``logZ_cu_sparse`` (CRF
normaliser, used by ``normalise`` and ``posteriors``/``viterbi``), and the
fwd/bwd score helpers. ``tests/test_crf_torch.py`` checks them against koi on CUDA.
"""

from __future__ import annotations

import os
import sys
import types
from collections import namedtuple

import torch

# --------------------------------------------------------------------------
# Semirings (identical definitions to koi.ctc so `S == Log` checks agree)
# --------------------------------------------------------------------------

semiring = namedtuple("semiring", ("zero", "one", "mul", "sum", "dsum"))


def max_grad(x, dim=0):
    return torch.zeros_like(x).scatter_(dim, x.argmax(dim, True), 1.0)


Log = semiring(zero=-1e38, one=0.0, mul=torch.add, sum=torch.logsumexp, dsum=torch.softmax)
Max = semiring(
    zero=-1e38,
    one=0.0,
    mul=torch.add,
    sum=(lambda x, dim=0: torch.max(x, dim=dim)[0]),
    dsum=max_grad,
)


def _is_log(S) -> bool:
    return S.zero == Log.zero and S.sum is torch.logsumexp


# --------------------------------------------------------------------------
# Metal kernels (Apple GPUs). Like koi's CUDA kernels, each launch runs the whole
# time loop: one threadgroup per batch item, one thread per lattice state, and the
# current lattice row in threadgroup memory. A Python loop over T instead costs
# several kernel launches per time step, which dominates at these model sizes.
# --------------------------------------------------------------------------

_METAL_SRC = r"""
#include <metal_stdlib>
using namespace metal;

// p = {T, N, C, NZ, use_max}
// alphas[t+1, n, c] = S.sum_k Ms[t, n, c, k] + alphas[t, n, idx[c, k]]
kernel void sparse_fwd(device const float* Ms [[buffer(0)]],
                       device const int* idx [[buffer(1)]],
                       device const float* v0 [[buffer(2)]],
                       device float* alphas [[buffer(3)]],
                       device const int* p [[buffer(4)]],
                       uint c [[thread_position_in_threadgroup]],
                       uint n [[threadgroup_position_in_grid]]) {
    const int T = p[0], N = p[1], C = p[2], NZ = p[3], use_max = p[4];
    threadgroup float a[1024];
    a[c] = v0[n * C + c];
    alphas[n * C + c] = a[c];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < T; t++) {
        const device float* m = Ms + ((long(t) * N + n) * C + c) * NZ;
        float v[8];
        float mx = -INFINITY;
        for (int k = 0; k < NZ; k++) {
            v[k] = m[k] + a[idx[c * NZ + k]];
            mx = max(mx, v[k]);
        }
        float r = mx;
        if (!use_max) {
            float sum = 0.0f;
            for (int k = 0; k < NZ; k++) sum += exp(v[k] - mx);
            r = mx + log(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[c] = r;
        alphas[((long(t) + 1) * N + n) * C + c] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// betas[t, n, j] = S.sum over edges leaving j: Ms[t, n, edge] + betas[t+1, n, dest]
kernel void sparse_bwd(device const float* Ms [[buffer(0)]],
                       device const int* edge [[buffer(1)]],
                       device const int* dest [[buffer(2)]],
                       device const float* vT [[buffer(3)]],
                       device float* betas [[buffer(4)]],
                       device const int* p [[buffer(5)]],
                       uint j [[thread_position_in_threadgroup]],
                       uint n [[threadgroup_position_in_grid]]) {
    const int T = p[0], N = p[1], C = p[2], NZ = p[3], use_max = p[4];
    threadgroup float b[1024];
    b[j] = vT[n * C + j];
    betas[(long(T) * N + n) * C + j] = b[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = T - 1; t >= 0; t--) {
        const device float* m = Ms + (long(t) * N + n) * C * NZ;
        float v[8];
        float mx = -INFINITY;
        for (int k = 0; k < NZ; k++) {
            v[k] = m[edge[j * NZ + k]] + b[dest[j * NZ + k]];
            mx = max(mx, v[k]);
        }
        float r = mx;
        if (!use_max) {
            float sum = 0.0f;
            for (int k = 0; k < NZ; k++) sum += exp(v[k] - mx);
            r = mx + log(sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        b[j] = r;
        betas[(long(t) * N + n) * C + j] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Edge posteriors for the Log semiring, one thread per (t, n, c):
// g[t, n, c, k] = w[n] * exp(alphas[t, n, idx[c, k]] + Ms[t, n, c, k] + betas[t+1, n, c] - logz[n])
kernel void sparse_grad(device const float* Ms [[buffer(0)]],
                        device const int* idx [[buffer(1)]],
                        device const float* alphas [[buffer(2)]],
                        device const float* betas [[buffer(3)]],
                        device const float* logz [[buffer(4)]],
                        device const float* w [[buffer(5)]],
                        device float* g [[buffer(6)]],
                        device const int* p [[buffer(7)]],
                        uint gid [[thread_position_in_grid]]) {
    const int T = p[0], N = p[1], C = p[2], NZ = p[3];
    const long total = long(T) * N * C;
    if (long(gid) >= total) return;
    const int c = gid % C;
    const long tn = gid / C;              // t * N + n
    const int n = tn % N;
    const device float* a = alphas + tn * C;
    const float b = betas[(tn + N) * C + c];
    const float z = logz[n], wn = w[n];
    for (int k = 0; k < NZ; k++) {
        const long e = long(gid) * NZ + k;
        g[e] = wn * exp(a[idx[c * NZ + k]] + Ms[e] + b - z);
    }
}

// Backward of the CTC score gather: one thread per (t, n) row adds the stay/move
// gradients into that row's score columns (repeats within a row add up; no atomics).
// p = {T, N, Cs, L}; out must be zeroed.
kernel void ctc_scatter(device const float* g_stay [[buffer(0)]],
                        device const float* g_move [[buffer(1)]],
                        device const long* stay_idx [[buffer(2)]],
                        device const long* move_idx [[buffer(3)]],
                        device float* out [[buffer(4)]],
                        device const int* p [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    const int T = p[0], N = p[1], Cs = p[2], L = p[3];
    if (long(gid) >= long(T) * N) return;
    const int n = gid % N;
    device float* row = out + long(gid) * Cs;
    for (int j = 0; j < L; j++) row[stay_idx[long(n) * L + j]] += g_stay[long(gid) * L + j];
    for (int j = 0; j < L - 1; j++) row[move_idx[long(n) * (L - 1) + j]] += g_move[long(gid) * (L - 1) + j];
}

// Simple (CTC numerator) lattice in log space. p = {T, N, L}
// alphas[t+1, j] = logaddexp(alphas[t, j] + stay[t, j], alphas[t, j-1] + move[t, j-1])
kernel void simple_fwd(device const float* stay [[buffer(0)]],
                       device const float* move [[buffer(1)]],
                       device float* alphas [[buffer(2)]],
                       device const int* p [[buffer(3)]],
                       uint j [[thread_position_in_threadgroup]],
                       uint n [[threadgroup_position_in_grid]]) {
    const int T = p[0], N = p[1], L = p[2];
    threadgroup float a[1024];
    a[j] = (j == 0) ? 0.0f : -1e38f;
    alphas[n * L + j] = a[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < T; t++) {
        float x = a[j] + stay[(long(t) * N + n) * L + j];
        float y = (j > 0) ? a[j - 1] + move[(long(t) * N + n) * (L - 1) + j - 1] : -1e38f;
        float mx = max(x, y);
        float r = mx + log(exp(x - mx) + exp(y - mx));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a[j] = r;
        alphas[((long(t) + 1) * N + n) * L + j] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// betas[t, j] = logaddexp(stay[t, j] + betas[t+1, j], move[t, j] + betas[t+1, j+1])
kernel void simple_bwd(device const float* stay [[buffer(0)]],
                       device const float* move [[buffer(1)]],
                       device const float* bT [[buffer(2)]],
                       device float* betas [[buffer(3)]],
                       device const int* p [[buffer(4)]],
                       uint j [[thread_position_in_threadgroup]],
                       uint n [[threadgroup_position_in_grid]]) {
    const int T = p[0], N = p[1], L = p[2];
    threadgroup float b[1024];
    b[j] = bT[n * L + j];
    betas[(long(T) * N + n) * L + j] = b[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = T - 1; t >= 0; t--) {
        float x = stay[(long(t) * N + n) * L + j] + b[j];
        float y = (j < L - 1) ? move[(long(t) * N + n) * (L - 1) + j] + b[j + 1] : -1e38f;
        float mx = max(x, y);
        float r = mx + log(exp(x - mx) + exp(y - mx));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        b[j] = r;
        betas[(long(t) * N + n) * L + j] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_metal_lib = None
MAX_STATES = 1024  # threads per threadgroup on Apple GPUs


def _metal():
    global _metal_lib
    if _metal_lib is None:
        _metal_lib = torch.mps.compile_shader(_METAL_SRC)
    return _metal_lib


def _use_metal(x, width) -> bool:
    return x.device.type == "mps" and width <= MAX_STATES and os.environ.get(
        "BASECALLER_CRF", ""
    ).lower() != "torch"


def _params(device, *vals):
    return torch.tensor(vals, dtype=torch.int32, device=device)


def _edges_by_source(idx, C, NZ, device):
    """Each source state appears exactly NZ times in idx (as the stay, and as the
    source of NZ-1 moves), so the edges can be grouped by source state."""
    order = torch.argsort(idx.reshape(-1).long().cpu(), stable=True)
    dest = (order // NZ).reshape(C, NZ)  # destination state of each edge, by source
    edge = order.reshape(C, NZ)  # flat edge index (c * NZ + k), by source
    return edge.to(device), dest.to(device)


# --------------------------------------------------------------------------
# Sparse CRF lattice: every state has NZ incoming edges given by ``idx``
# --------------------------------------------------------------------------


def fwd_scores_sparse(Ms, idx, v0, S=Log, K=1):
    """alpha[t+1, n, c] = S.sum_k Ms[t, n, c, k] * alpha[t, n, idx[c, k]]. Returns (T+1, N, C)."""
    T, N, C, NZ = Ms.shape
    if _use_metal(Ms, C):
        alphas = Ms.new_empty((T + 1, N, C))
        _metal().sparse_fwd(
            Ms.detach().float().contiguous(),
            idx.to(device=Ms.device, dtype=torch.int32).contiguous(),
            v0.float().contiguous(),
            alphas,
            _params(Ms.device, T, N, C, NZ, int(not _is_log(S))),
            threads=N * C,
            group_size=C,
        )
        return alphas
    idx = idx.to(device=Ms.device, dtype=torch.long)
    alphas = Ms.new_empty((T + 1, N, C))
    alphas[0] = v0
    a = v0
    for t in range(T):
        a = S.sum(S.mul(Ms[t], a[:, idx]), dim=-1)
        alphas[t + 1] = a
    return alphas


def bwd_scores_sparse(Ms, idx, vT, S=Log, K=1):
    """beta[t, n, j] = S.sum over edges (c, k) with idx[c, k] == j of Ms[t, n, c, k] * beta[t+1, n, c]."""
    T, N, C, NZ = Ms.shape
    edge, dest = _edges_by_source(idx, C, NZ, Ms.device)
    betas = Ms.new_empty((T + 1, N, C))
    if _use_metal(Ms, C):
        _metal().sparse_bwd(
            Ms.detach().float().contiguous(),
            edge.int().contiguous(),
            dest.int().contiguous(),
            vT.float().contiguous(),
            betas,
            _params(Ms.device, T, N, C, NZ, int(not _is_log(S))),
            threads=N * C,
            group_size=C,
        )
        return betas
    betas[T] = vT
    b = vT
    for t in range(T - 1, -1, -1):
        m = Ms[t].reshape(N, C * NZ)[:, edge]  # (N, C, NZ)
        b = S.sum(S.mul(m, b[:, dest]), dim=-1)
        betas[t] = b
    return betas


class _LogZSparse(torch.autograd.Function):
    """Same forward/backward structure as koi's ``_LogZ``."""

    @staticmethod
    def forward(ctx, Ms, idx, v0, vT, S, K):
        with torch.no_grad():
            alphas = fwd_scores_sparse(Ms, idx, v0, S)
        ctx.save_for_backward(Ms, idx, alphas, vT)
        ctx.semiring = S
        return S.sum(S.mul(alphas[-1], vT), dim=1)

    @staticmethod
    def backward(ctx, grad):
        Ms, idx, alphas, vT = ctx.saved_tensors
        S = ctx.semiring
        T, N, C, NZ = Ms.shape
        with torch.no_grad():
            betas = bwd_scores_sparse(Ms, idx, vT, S)
            if _is_log(S) and _use_metal(Ms, C):
                # Normalising by the total logZ equals koi's per-step softmax (every
                # path crosses exactly one edge per step), in one elementwise pass.
                logz = torch.logsumexp(alphas[-1] + vT, dim=1).float().contiguous()
                g = torch.empty_like(Ms, dtype=torch.float32)
                _metal().sparse_grad(
                    Ms.detach().float().contiguous(),
                    idx.to(device=Ms.device, dtype=torch.int32).contiguous(),
                    alphas, betas, logz, grad.float().contiguous(), g,
                    _params(Ms.device, T, N, C, NZ),
                    threads=T * N * C,
                )
                return g, None, None, None, None, None
            i = idx.to(device=Ms.device, dtype=torch.long)
            # Score of every path through edge (t, c, k): alpha into the source,
            # the edge, and beta out of the destination, normalised per time step
            # exactly like koi (softmax for Log, one-hot argmax for Max). Done in
            # blocks of time steps to bound memory.
            g = torch.empty_like(Ms)
            step = max(1, (1 << 24) // max(1, N * C * NZ))
            for t0 in range(0, T, step):
                t1 = min(T, t0 + step)
                e = alphas[t0:t1][:, :, i] + Ms[t0:t1] + betas[t0 + 1 : t1 + 1, :, :, None]
                g[t0:t1] = S.dsum(e.reshape(t1 - t0, N, -1), dim=2).reshape(t1 - t0, N, C, NZ)
        return grad[None, :, None, None] * g, None, None, None, None, None


def logZ_sparse(Ms, idx, v0, vT, S=Log, K=1):
    return _LogZSparse.apply(Ms, idx, v0, vT, S, K)


# --------------------------------------------------------------------------
# Simple lattice (the CTC numerator): stay on target position j or move to j+1
# --------------------------------------------------------------------------


def _simple_scores(stay_scores, move_scores, bT):
    """Forward and backward scores of the simple lattice, Log semiring. (T+1, N, L) each."""
    T, N, L = stay_scores.shape
    if _use_metal(stay_scores, L):
        dev = stay_scores.device
        stay, move = stay_scores.float().contiguous(), move_scores.float().contiguous()
        alphas, betas = stay.new_empty((T + 1, N, L)), stay.new_empty((T + 1, N, L))
        p = _params(dev, T, N, L)
        _metal().simple_fwd(stay, move, alphas, p, threads=N * L, group_size=L)
        _metal().simple_bwd(stay, move, bT.float().contiguous(), betas, p, threads=N * L, group_size=L)
        return alphas, betas
    zero = stay_scores.new_full((N, 1), Log.zero)
    alphas = stay_scores.new_empty((T + 1, N, L))
    a = stay_scores.new_full((N, L), Log.zero)
    a[:, 0] = Log.one
    alphas[0] = a
    for t in range(T):
        a = torch.logaddexp(a + stay_scores[t], torch.cat([zero, a[:, :-1] + move_scores[t]], 1))
        alphas[t + 1] = a
    betas = stay_scores.new_empty((T + 1, N, L))
    b = bT
    betas[T] = b
    for t in range(T - 1, -1, -1):
        b = torch.logaddexp(stay_scores[t] + b, torch.cat([move_scores[t] + b[:, 1:], zero], 1))
        betas[t] = b
    return alphas, betas


class _LogZSimple(torch.autograd.Function):
    """koi.ctc.LogZ for the Log semiring: forward/backward scores, then edge posteriors."""

    @staticmethod
    def forward(ctx, stay_scores, move_scores, target_lengths):
        T, N, L = stay_scores.shape
        with torch.no_grad():
            bT = stay_scores.new_full((N, L), Log.zero)
            bT[torch.arange(N), target_lengths.to(stay_scores.device).long() - 1] = Log.one
            alphas, betas = _simple_scores(stay_scores, move_scores, bT)
            logz = torch.logsumexp(alphas[-1] + bT, dim=1)
        ctx.save_for_backward(stay_scores, move_scores, alphas, betas, logz)
        return logz

    @staticmethod
    def backward(ctx, grad):
        stay_scores, move_scores, alphas, betas, logz = ctx.saved_tensors
        with torch.no_grad():
            z = logz[None, :, None]
            g_stay = torch.exp(alphas[:-1] + stay_scores + betas[1:] - z)
            g_move = torch.exp(alphas[:-1, :, :-1] + move_scores + betas[1:, :, 1:] - z)
            w = grad[None, :, None]
        return g_stay * w, g_move * w, None


def logZ_simple(stay_scores, move_scores, target_lengths, S=Log):
    """koi.ctc.logZ_cu: stay_scores (T, N, L), move_scores (T, N, L-1); ends at length-1."""
    if _is_log(S):
        return _LogZSimple.apply(stay_scores, move_scores, target_lengths)
    # Max semiring (only for viterbi_alignments, unused here): plain autograd loop.
    T, N, L = stay_scores.shape
    zero = stay_scores.new_full((N, 1), S.zero)
    a = stay_scores.new_full((N, L), S.zero)
    a[:, 0] = S.one
    for t in range(T):
        a = torch.maximum(a + stay_scores[t], torch.cat([zero, a[:, :-1] + move_scores[t]], 1))
    end = (target_lengths.to(a.device).long() - 1)[:, None]
    return a.gather(1, end)[:, 0]


def viterbi_alignments_simple(stay_scores, move_scores, target_lengths):
    stay_scores = stay_scores.detach().requires_grad_()
    move_scores = move_scores.detach().requires_grad_()
    with torch.enable_grad():
        logZ_simple(stay_scores, move_scores, target_lengths, Max).sum().backward()
    alignments = stay_scores.grad.clone()
    alignments[:, :, :-1] += move_scores.grad
    return alignments


class _CTCGather(torch.autograd.Function):
    """scores.gather for the CTC stay/move scores, with a Metal backward."""

    @staticmethod
    def forward(ctx, scores, stay_idx, move_idx):
        T = scores.shape[0]
        stay = scores.gather(2, stay_idx.expand(T, -1, -1))
        move = scores.gather(2, move_idx.expand(T, -1, -1))
        ctx.save_for_backward(stay_idx, move_idx)
        ctx.shape = scores.shape
        return stay, move

    @staticmethod
    def backward(ctx, g_stay, g_move):
        stay_idx, move_idx = ctx.saved_tensors
        T, N, Cs = ctx.shape
        L = stay_idx.shape[1]
        out = g_stay.new_zeros((T, N, Cs), dtype=torch.float32)
        _metal().ctc_scatter(
            g_stay.float().contiguous(),
            g_move.float().contiguous(),
            stay_idx.long().contiguous(),
            move_idx.long().contiguous(),
            out,
            _params(out.device, T, N, Cs, L),
            threads=T * N,
        )
        return out, None, None


def _patch_prepare_ctc_scores(CTC_CRF):
    """Same as bonito's CTC_CRF.prepare_ctc_scores, but the gather's backward runs as
    a Metal kernel on MPS (torch's scatter_add there costs ~100 ms per step)."""
    original = CTC_CRF.prepare_ctc_scores

    def prepare_ctc_scores(self, scores, targets):
        if not _use_metal(scores, 0):
            return original(self, scores, targets)
        targets = torch.clamp(targets - 1, 0)
        scores = scores.to(torch.float32)
        n = targets.size(1) - (self.state_len - 1)
        stay_indices = sum(
            targets[:, i : n + i] * self.n_base ** (self.state_len - i - 1)
            for i in range(self.state_len)
        ) * len(self.alphabet)
        move_indices = stay_indices[:, 1:] + targets[:, : n - 1] + 1
        return _CTCGather.apply(scores, stay_indices, move_indices)

    CTC_CRF.prepare_ctc_scores = prepare_ctc_scores


# --------------------------------------------------------------------------
# Wiring into bonito
# --------------------------------------------------------------------------


def _import_koi() -> bool:
    """True if the real koi imports (it can be installed but unusable, e.g. no CUDA libs)."""
    if "koi._stub" in sys.modules:
        return False
    try:
        import koi.ctc  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def koi_available() -> bool:
    return _import_koi()


def _force_torch() -> bool:
    """BASECALLER_CRF=torch uses these kernels even on CUDA (for parity tests)."""
    return os.environ.get("BASECALLER_CRF", "").lower() == "torch"


def _install_koi_stub():
    """A minimal ``koi`` package so ``import bonito.crf.model`` works without koi."""
    koi = types.ModuleType("koi")
    koi.__path__ = []
    ctc = types.ModuleType("koi.ctc")
    lstm = types.ModuleType("koi.lstm")
    decode = types.ModuleType("koi.decode")
    stub = types.ModuleType("koi._stub")

    class SequenceDist:
        def posteriors(self, scores, S=Log):
            x = scores.detach().requires_grad_()
            with torch.enable_grad():
                y = self.logZ(x, S).sum()
                return torch.autograd.grad(y, x)[0].detach()

    ctc.SequenceDist = SequenceDist
    ctc.semiring, ctc.Log, ctc.Max = semiring, Log, Max
    ctc.logZ_cu = logZ_simple
    ctc.viterbi_alignments = viterbi_alignments_simple
    ctc.logZ_cu_sparse = logZ_sparse
    ctc.fwd_scores_cu_sparse = fwd_scores_sparse
    ctc.bwd_scores_cu_sparse = bwd_scores_sparse

    def _cuda_only(*a, **k):
        raise RuntimeError("this koi kernel is CUDA-only and koi is not installed here")

    # Used by bonito's own LSTM models and beam-search basecaller, not by this project.
    lstm.update_graph = _cuda_only
    decode.beam_search = decode.to_str = _cuda_only
    koi.ctc, koi.lstm, koi.decode = ctc, lstm, decode
    sys.modules.update(
        {"koi": koi, "koi.ctc": ctc, "koi.lstm": lstm, "koi.decode": decode, "koi._stub": stub}
    )


_installed = False


def install():
    """Make bonito's CTC-CRF run on any device. Idempotent; call before using bonito."""
    global _installed
    if _installed:
        return
    have_koi = _import_koi()
    if not have_koi:
        for name in [m for m in sys.modules if m == "koi" or m.startswith("koi.")]:
            del sys.modules[name]  # drop a half-imported real koi
        _install_koi_stub()

    import bonito.crf.model as bcm

    _patch_prepare_ctc_scores(bcm.CTC_CRF)

    if have_koi:
        import koi.ctc as kc

        # bonito passes koi's own Log/Max; the torch versions only use their
        # zero/one/mul/sum/dsum fields, which are defined identically.
        def pick(cuda_fn, torch_fn):
            def f(x, *args, **kwargs):
                if x.is_cuda and not _force_torch():
                    return cuda_fn(x, *args, **kwargs)
                return torch_fn(x, *args, **kwargs)

            return f

        bcm.logZ_cu = pick(kc.logZ_cu, logZ_simple)
        bcm.viterbi_alignments = pick(kc.viterbi_alignments, viterbi_alignments_simple)
        bcm.logZ_cu_sparse = pick(kc.logZ_cu_sparse, logZ_sparse)
        bcm.fwd_scores_cu_sparse = pick(kc.fwd_scores_cu_sparse, fwd_scores_sparse)
        bcm.bwd_scores_cu_sparse = pick(kc.bwd_scores_cu_sparse, bwd_scores_sparse)
    _installed = True


def default_device() -> str:
    """cuda if present, else Apple's mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
