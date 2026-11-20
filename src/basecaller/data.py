# CITE: AI
"""Load squigulator reads (POD5) and their truth sequences (FASTA).

Squigulator writes no signal-to-base alignment, so we can't cut reads into
labelled fixed-size chunks. Instead we train on *whole reads*. The CTC-CRF loss
only needs the read's full label sequence. Reads are capped at ``max_bases`` to
bound GPU memory, then grouped into batches of similar length to keep padding
low.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import torch

DATA_ROOT = "data/matthew_handoff_final"
# Same squigulator 0.5.0 command and seed as DATA_ROOT, plus `-c <paf>` for the
# per-base dwell (signal samples per base). Read from BLOW5; see flake.nix.
PAF_ROOT = "data/squigulator_paf"
KMER = 6  # squigulator dna-r9-prom pore model
BASE_TO_INT = {b: i + 1 for i, b in enumerate("ACGT")}  # 0 is the CTC blank / padding


@dataclass
class Read:
    read_id: str
    signal: np.ndarray  # normalised float32
    seq: str
    dwell: np.ndarray | None = None  # samples per base, read order (from the PAF; see load_reads_paf)

    @property
    def target(self) -> np.ndarray:
        return np.fromiter((BASE_TO_INT[b] for b in self.seq), dtype=np.int64, count=len(self.seq))


def read_fasta(path: str) -> dict[str, str]:
    seqs, cur, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur, buf = line[1:].split()[0], []
            elif line:
                buf.append(line.upper())
    if cur is not None:
        seqs[cur] = "".join(buf)
    return seqs


def med_mad_normalise(pa: np.ndarray) -> np.ndarray:
    med = np.median(pa)
    mad = np.median(np.abs(pa - med)) * 1.4826
    return ((pa - med) / max(mad, 1e-6)).astype(np.float32)


def dataset_paths(bps: int, root: str = DATA_ROOT) -> tuple[str, str]:
    pod5_path = glob.glob(os.path.join(root, "signals", "pod5", f"*_{bps}bps_*.pod5"))
    fasta = glob.glob(os.path.join(root, "truth*", f"*_{bps}bps_*.fasta"))
    if len(pod5_path) != 1 or len(fasta) != 1:
        raise FileNotFoundError(f"expected one pod5 and one fasta for {bps} bps under {root}")
    return pod5_path[0], fasta[0]


def load_reads(bps: int, root: str = DATA_ROOT, min_bases: int = 500, max_bases: int = 4000) -> list[Read]:
    import pod5

    pod5_path, fasta_path = dataset_paths(bps, root)
    truth = read_fasta(fasta_path)
    reads = []
    with pod5.Reader(pod5_path) as reader:
        for rec in reader.reads():
            rid = str(rec.read_id)
            seq = truth.get(rid)
            if seq is None or not (min_bases <= len(seq) <= max_bases) or set(seq) - set("ACGT"):
                continue
            reads.append(Read(rid, med_mad_normalise(rec.signal_pa), seq))
    return reads


def read_paf_dwells(path: str) -> dict[str, np.ndarray]:
    """Per-k-mer dwell from squigulator's PAF (`ss:Z:` tag), in read (FASTA) order on
    both strands. There are len(seq) - k + 1 entries (k = 6 for dna-r9-prom) and they
    sum to the full signal length.
    """
    out = {}
    with open(path) as fh:
        for line in fh:
            t = line.rstrip("\n").split("\t")
            ss = next(x[5:] for x in t[12:] if x.startswith("ss:Z:"))
            out[t[0]] = np.array([int(v) for v in ss.split(",") if v], dtype=np.int64)
    return out


def load_reads_paf(bps: int, root: str = PAF_ROOT, min_bases: int = 500,
                   max_bases: int = 4000) -> list[Read]:
    import pyslow5

    stem = os.path.join(root, f"ecoli_{bps}bps")
    truth = read_fasta(stem + ".fasta")
    dwells = read_paf_dwells(stem + ".paf")
    reads = []
    for rec in pyslow5.Open(stem + ".blow5", "r").seq_reads(pA=True):
        rid = rec["read_id"]
        seq, dwell = truth.get(rid), dwells.get(rid)
        if seq is None or dwell is None or not (min_bases <= len(seq) <= max_bases) \
                or set(seq) - set("ACGT"):
            continue
        sig = np.asarray(rec["signal"], dtype=np.float32)
        k = len(seq) - len(dwell) + 1
        if k != KMER or dwell.sum() != len(sig):
            raise ValueError(f"PAF dwell does not match read {rid} (k={k})")
        # give each k-mer's samples to its centre base; the k-1 edge bases get none
        per_base = np.zeros(len(seq), dtype=np.int64)
        per_base[k // 2: k // 2 + len(dwell)] = dwell
        reads.append(Read(rid, med_mad_normalise(sig), seq, per_base))
    return reads


def split(reads: list[Read], n_valid: int, seed: int = 0) -> tuple[list[Read], list[Read]]:
    idx = np.random.default_rng(seed).permutation(len(reads))
    valid = [reads[i] for i in idx[:n_valid]]
    train = [reads[i] for i in idx[n_valid:]]
    return train, valid


def samples_per_base(reads: list[Read]) -> float:
    return float(sum(len(r.signal) for r in reads) / sum(len(r.seq) for r in reads))


def make_batches(reads: list[Read], max_cells: float, stride: int, rng: np.random.Generator):
    """Group reads of similar length into batches.

    The CTC-CRF loss on a whole read builds a (frames x bases) lattice, so memory
    goes like batch * T_frames * L_bases. We cap that product at ``max_cells``.
    """
    order = sorted(range(len(reads)), key=lambda i: len(reads[i].signal))
    batches, cur, t_max, l_max = [], [], 0, 0
    for i in order:
        t = len(reads[i].signal) / stride
        l = len(reads[i].seq)
        nt, nl = max(t_max, t), max(l_max, l)
        if cur and (len(cur) + 1) * nt * nl > max_cells:
            batches.append(cur)
            cur, nt, nl = [], t, l
        cur.append(i)
        t_max, l_max = nt, nl
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return [[reads[i] for i in b] for b in batches]


def collate(batch: list[Read], stride: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # pad the signal to a multiple of the stride so frames line up
    t = max(len(r.signal) for r in batch)
    t = -(-t // stride) * stride
    x = torch.zeros(len(batch), 1, t)
    lmax = max(len(r.seq) for r in batch)
    y = torch.zeros(len(batch), lmax, dtype=torch.int64)
    lens = torch.zeros(len(batch), dtype=torch.int64)
    for i, r in enumerate(batch):
        x[i, 0, : len(r.signal)] = torch.from_numpy(r.signal)
        y[i, : len(r.seq)] = torch.from_numpy(r.target)
        lens[i] = len(r.seq)
    return x.to(device), y.to(device), lens.to(device)


# --------------------------------------------------------------------------
# Fixed-size labelled chunks, bonito-style
# --------------------------------------------------------------------------
#
# A bootstrap model basecalls each `chunk_len`-sample window of a read. We find
# that call in the read's truth sequence (edlib infix alignment near where we
# expect it, about chunk_start / samples_per_base), then use the matched truth
# span as the chunk's label. Truth bases are exact; only the span edges come
# from the bootstrap model, and chunks whose call matches poorly are dropped.


@dataclass
class Chunks:
    signal: np.ndarray   # (N, chunk_len) float32
    targets: np.ndarray  # (N, L_max) int64, 0-padded
    lengths: np.ndarray  # (N,) int64

    def __len__(self):
        return len(self.lengths)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, signal=self.signal, targets=self.targets, lengths=self.lengths)

    @classmethod
    def load(cls, path: str) -> Chunks:
        z = np.load(path)
        return cls(z["signal"], z["targets"], z["lengths"])


def build_chunks(reads: list[Read], model, chunk_len: int = 4000, batch_size: int = 64,
                 max_err: float = 0.3, device: str = "cuda") -> tuple[Chunks, dict]:
    import edlib

    spb = samples_per_base(reads)
    windows = [(r, s) for r in reads for s in range(0, len(r.signal) - chunk_len + 1, chunk_len)]
    sigs, labels, n_drop = [], [], 0
    model.to(device).eval()
    for i in range(0, len(windows), batch_size):
        part = windows[i:i + batch_size]
        x = torch.from_numpy(np.stack([r.signal[s:s + chunk_len] for r, s in part]))[:, None].to(device)
        with torch.no_grad():
            scores = model(x)
        with torch.enable_grad():
            calls = model.decode_batch(scores.float())
        for (r, s), call in zip(part, calls):
            margin = int(100 + chunk_len / spb / 4)
            lo = max(0, int(s / spb) - margin)
            hi = min(len(r.seq), int((s + chunk_len) / spb) + margin)
            if len(call) < 0.5 * chunk_len / spb:
                n_drop += 1
                continue
            aln = edlib.align(call, r.seq[lo:hi], mode="HW", task="locations")
            if aln["editDistance"] < 0 or aln["editDistance"] > max_err * len(call):
                n_drop += 1
                continue
            a, b = aln["locations"][0]
            labels.append(r.seq[lo + a: lo + b + 1])
            sigs.append(r.signal[s:s + chunk_len])
    lmax = max(len(l) for l in labels)
    targets = np.zeros((len(labels), lmax), dtype=np.int64)
    for j, l in enumerate(labels):
        targets[j, :len(l)] = [BASE_TO_INT[c] for c in l]
    chunks = Chunks(np.stack(sigs), targets, np.array([len(l) for l in labels], dtype=np.int64))
    return chunks, {"windows": len(windows), "kept": len(labels), "dropped": n_drop}


def chunks_from_alignment(reads: list[Read], chunk_len: int = 4000) -> tuple[Chunks, dict]:
    """Exact chunk labels from the simulator's dwells: a window's label is every base
    (k-mer centre) whose first sample lies inside it. No bootstrap model needed."""
    sigs, labels = [], []
    for r in reads:
        starts = np.concatenate([[0], np.cumsum(r.dwell)[:-1]])
        for s in range(0, len(r.signal) - chunk_len + 1, chunk_len):
            i, j = np.searchsorted(starts, [s, s + chunk_len])
            if j > i:
                sigs.append(r.signal[s:s + chunk_len])
                labels.append(r.seq[i:j])
    lmax = max(len(l) for l in labels)
    targets = np.zeros((len(labels), lmax), dtype=np.int64)
    for k, l in enumerate(labels):
        targets[k, :len(l)] = [BASE_TO_INT[c] for c in l]
    chunks = Chunks(np.stack(sigs), targets, np.array([len(l) for l in labels], dtype=np.int64))
    return chunks, {"windows": len(labels), "kept": len(labels), "dropped": 0}
