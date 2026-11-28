# CITE: AI
"""Load squigulator reads (BLOW5), their truth sequences (FASTA) and per-base
dwells (PAF), and cut them into fixed-size labelled chunks for training.

Squigulator's PAF (`-c`) gives the number of signal samples for every k-mer, so
each chunk's label is exactly the bases whose signal falls inside it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

# squigulator 0.5.0 (see flake.nix) with `-c <paf>` for the per-base dwell
# (signal samples per base). Read from BLOW5.
PAF_ROOT = "data/squigulator_paf"
KMER = 6  # squigulator dna-r9-prom pore model

# Simulated platforms (squigulator -x profile). Same E. coli reference, 1000 reads, 10 kb
# mean length, seed 42 for each; see each directory's *.log for the exact command.
#   kmer: pore-model k (PAF dwells are per k-mer); sample_rate: squigulator's default for
#   the profile; paf_root: generated data; cache: subdirectory of --cache-dir ("" = top level).
PLATFORMS = {
    "dna-r9-prom": dict(kmer=6, sample_rate=4000, paf_root=PAF_ROOT, cache=""),
    "dna-r10-prom": dict(kmer=9, sample_rate=5000, paf_root="data/squigulator_paf_r10",
                         cache="r10"),
    # Same squigulator profiles with the sampling rate swapped (--sample-rate), to separate
    # the pore model from the sampling rate: R9 at R10's 5 kHz and R10 at R9's 4 kHz.
    "dna-r9-prom-5k": dict(kmer=6, sample_rate=5000, paf_root="data/squigulator_paf_r9_5k",
                           cache="r9_5k"),
    "dna-r10-prom-4k": dict(kmer=9, sample_rate=4000, paf_root="data/squigulator_paf_r10_4k",
                            cache="r10_4k"),
}
DEFAULT_PLATFORM = "dna-r9-prom"
BASE_TO_INT = {b: i + 1 for i, b in enumerate("ACGT")}  # 0 is the CTC blank / padding


@dataclass
class Read:
    read_id: str
    signal: np.ndarray  # normalised float32
    seq: str
    dwell: np.ndarray  # samples per base, read order (from the PAF; see load_reads_paf)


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


def load_reads_paf(
    bps: int, root: str = PAF_ROOT, min_bases: int = 500, max_bases: int = 4000,
    kmer: int = KMER,
) -> list[Read]:
    import pyslow5

    stem = os.path.join(root, f"ecoli_{bps}bps")
    truth = read_fasta(stem + ".fasta")
    dwells = read_paf_dwells(stem + ".paf")
    reads = []
    for rec in pyslow5.Open(stem + ".blow5", "r").seq_reads(pA=True):
        rid = rec["read_id"]
        seq, dwell = truth.get(rid), dwells.get(rid)
        if (
            seq is None
            or dwell is None
            or not (min_bases <= len(seq) <= max_bases)
            or set(seq) - set("ACGT")
        ):
            continue
        sig = np.asarray(rec["signal"], dtype=np.float32)
        k = len(seq) - len(dwell) + 1
        if k != kmer or dwell.sum() != len(sig):
            raise ValueError(f"PAF dwell does not match read {rid} (k={k})")
        # give each k-mer's samples to its centre base; the k-1 edge bases get none
        per_base = np.zeros(len(seq), dtype=np.int64)
        per_base[k // 2 : k // 2 + len(dwell)] = dwell
        reads.append(Read(rid, med_mad_normalise(sig), seq, per_base))
    return reads


def split(
    reads: list[Read], n_valid: int, seed: int = 0
) -> tuple[list[Read], list[Read]]:
    idx = np.random.default_rng(seed).permutation(len(reads))
    valid = [reads[i] for i in idx[:n_valid]]
    train = [reads[i] for i in idx[n_valid:]]
    return train, valid


def samples_per_base(reads: list[Read]) -> float:
    return float(sum(len(r.signal) for r in reads) / sum(len(r.seq) for r in reads))


# --------------------------------------------------------------------------
# Fixed-size labelled chunks, bonito-style
# --------------------------------------------------------------------------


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
