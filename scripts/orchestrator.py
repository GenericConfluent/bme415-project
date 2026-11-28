# CITE: AI
"""Coordinate a compute sweep across several machines.

The orchestrator runs the same bracket-and-bisect search as ``basecaller.sweep``,
once per translocation speed, all speeds at the same time (one thread each). Each
model a search needs becomes a *job* in a shared queue; harnesses
(``scripts/harness.py``, one per machine) poll for jobs, train them and submit the
result. Results are keyed exactly like ``basecaller.sweep`` (``trial_key``), so any
model already in ``--out`` or a ``--reuse`` file is never trained again, and a
stopped orchestrator can be restarted without losing work.

    .venv/bin/python scripts/orchestrator.py --run-dir results/v3 \\
        --distributions linear_neg_last5 --target 0.93 --tol 0.001 --bracket \\
        --start 250=3500,300=3500,350=5000,400=9000,450=20000 \\
        --reuse results/v2/sweep.jsonl

All ``basecaller.sweep`` options apply (protocol, seeds, CI, search). The protocol
options are sent to every harness with each job, and a harness refuses a job whose
key it cannot reproduce.

Endpoints (JSON over HTTP; listen on 127.0.0.1 and tunnel remote harnesses over SSH):
    POST /register  {name, host, device}            -> {worker}
    GET  /next?worker=ID                            -> {action: wait|train|exit, ...}
    POST /heartbeat {worker, key, step, loss}       -> keeps the job's lease alive
    POST /submit    {worker, key, row}
    POST /fail      {worker, key, error}            -> retried up to --max-attempts
    POST /cancel    {worker, key}                   -> back on the queue (harness exit)
    GET  /status                                    -> workers, queue, searches

Several sweeps at once (``--plan plan.json``): a list of
``{"name", "distribution", "targets", "platform", "start"}``; each sweep gets its own
searches, logs and summaries, and all of them share the queue and the workers, so one
sweep's slow tail never leaves machines idle while another has work.
A sweep with ``"grid": {"<bps>": [budget, ...]}`` (and optional ``"seeds"``, default
--min-seeds) is a probe instead of a search: it trains every listed budget at those
speeds with that many seeds, all queued at once, and writes ``grid_<name>.csv``.
A sweep's ``"protocol": {"steps": 12000}`` overrides protocol options for its jobs only.

Scheduling: queued jobs first (a worker gets one whose speed data it already has loaded
when it can); a worker much slower than the rest (median train time > --slow-factor x the
fastest, or a --slow-devices device before it has timings) only takes a queued job when
no idle faster worker would. A fast worker with nothing queued backs up a job running on
a slow one (first result wins), else trains the next seed an open search is likely to ask
for at its current budget (``--speculate``). Searches ask for seeds in a fixed order, so
pre-trained seeds change only timing, never which models a search measures.

Logs (in --run-dir): orchestrator.log (everything), <bps>bps.log (each search's
budget-by-budget progress, same format as basecaller.sweep), plus a status line
every --status-every seconds.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import os
import sys
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Annotated, Literal, Union

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from basecaller.sweep import build_parser, load_results, search, trial_key

# Options that change what a trained model is; sent to harnesses with each job.
PROTOCOL = [
    "layers", "state_len", "stride", "kernel", "steps", "batch_size", "lr",
    "chunk_len", "n_valid", "max_eval_bases", "min_coverage", "platform",
]

log = logging.getLogger("orch")


# --------------------------------------------------------------------------
# Wire types (shared with harness.py)
# --------------------------------------------------------------------------


class Job(BaseModel):
    key: str
    bps: int
    dist: str
    budget: float
    seed: int
    protocol: dict


class WaitAction(BaseModel):
    action: Literal["wait"] = "wait"
    duration: float


class TrainAction(BaseModel):
    action: Literal["train"] = "train"
    job: Job


class ExitAction(BaseModel):
    action: Literal["exit"] = "exit"
    reason: str


Action = Annotated[Union[WaitAction, TrainAction, ExitAction], Field(discriminator="action")]


class Register(BaseModel):
    name: str
    host: str
    device: str


class Heartbeat(BaseModel):
    worker: str
    key: str | None = None
    step: int | None = None
    loss: float | None = None


class Submit(BaseModel):
    worker: str
    key: str
    row: dict


class Fail(BaseModel):
    worker: str
    key: str
    error: str


class Cancel(BaseModel):
    worker: str
    key: str


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------


@dataclass
class JobState:
    job: Job
    status: str = "pending"  # pending | running | done | failed
    worker: str | None = None
    started: float = 0.0
    last_beat: float = 0.0
    step: int | None = None
    loss: float | None = None
    attempts: int = 0
    error: str | None = None
    row: dict | None = None
    done: threading.Event = field(default_factory=threading.Event)
    speculative: bool = False  # trained ahead of a search's request
    queued_at: float = field(default_factory=time.time)
    backup: str | None = None  # second worker running the same job


@dataclass
class Worker:
    id: str
    name: str
    host: str
    device: str
    registered: float
    last_seen: float
    current: str | None = None
    completed: int = 0
    train_s: list = field(default_factory=list)
    loaded: list = field(default_factory=list)  # (platform, bps) of recent jobs, newest last

    def median_s(self):
        t = sorted(self.train_s[-10:])
        return t[len(t) // 2] if t else None


@dataclass
class SearchState:
    bps: int
    target: float
    tag: str  # "<bps>" for a single target, else "<pct>@<bps>"; "<sweep>:" prefix with --plan
    sweep: dict = field(default_factory=dict)
    args: object = None  # this search's options (distribution, platform, target, start)
    status: str = "running"  # running | done | failed
    want: tuple | None = None  # (budget, seeds) the search is waiting on
    budgets: list = field(default_factory=list)  # measure() summaries, in order
    best: dict | None = None
    error: str | None = None


class Orchestrator:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.results = {}
        for path in args.reuse:
            self.results.update(load_results(path))
        reused = len(self.results)
        own = load_results(args.out)
        for row in own.values():
            row["_in_out"] = True  # already in this run's file; don't copy again
        self.results.update(own)
        self.jobs: dict[str, JobState] = {}
        self.queue: deque[str] = deque()
        self.workers: dict[str, Worker] = {}
        self.searches: dict[str, SearchState] = {}
        for sw in args.sweeps:
            for t in sw["targets"]:
                for b in sweep_bps(sw, args):
                    tag = search_tag(t, b, sw["targets"], sw["name"])
                    self.searches[tag] = SearchState(b, t, tag, sw, search_args(args, sw, t, b))
        self.started = time.time()
        self.trained_here = 0
        self.ahead_failed: set[str] = set()  # train-ahead keys that failed; not retried ahead
        self.finished = threading.Event()
        log.info(
            "loaded %d cached results (%d from --reuse, %d from %s)",
            len(self.results), reused, len(self.results) - reused, args.out,
        )

    # ---- called from search threads -------------------------------------

    def _job(self, sargs, bps, dist, budget, seed) -> Job:
        return Job(key=trial_key(bps, dist, budget, seed, sargs), bps=bps, dist=dist,
                   budget=budget, seed=seed, protocol={k: getattr(sargs, k) for k in PROTOCOL})

    def trainer(self, st: SearchState, slog: logging.Logger):
        """``trainer(budget, seeds) -> rows`` for basecaller.sweep.search: cached rows
        are returned at once, the rest are queued and waited for."""
        sargs, bps, dist = st.args, st.bps, st.args.distributions[0]

        def train(budget, seeds):
            states = []
            with self.lock:
                for seed in seeds:
                    job = self._job(sargs, bps, dist, budget, seed)
                    key = job.key
                    if key in self.results:
                        states.append(self._cached(key))
                        continue
                    if key not in self.jobs:
                        self.jobs[key] = JobState(job)
                        self.queue.append(key)
                    elif self.jobs[key].speculative:
                        self.jobs[key].speculative = False  # now wanted
                    states.append(self.jobs[key])
                st.want = (budget, list(seeds))
            queued = [s.job.seed for s in states if not s.done.is_set()]
            if queued:
                slog.info(f"  queued budget {round(budget)} seeds {queued}")
            rows = []
            try:
                for s in states:
                    s.done.wait()
                    if s.status == "failed":
                        raise RuntimeError(f"job {s.job.key} failed: {s.error}")
                    rows.append(s.row)
            finally:
                st.want = None
            return rows

        return train

    def _cached(self, key) -> JobState:
        row = self.results[key]
        s = JobState(Job(key=key, bps=row["bps"], dist=row["distribution"],
                         budget=row["budget"], seed=row["seed"], protocol={}),
                     status="done", row=row)
        s.done.set()
        if not row.get("_in_out"):  # copy reused rows into this run's results file
            self._append(row)
        return s

    def _append(self, row):
        row["_in_out"] = True
        with open(self.args.out, "a") as fh:
            fh.write(json.dumps({k: v for k, v in row.items() if k != "_in_out"}) + "\n")

    def run_search(self, tag: str):
        st = self.searches[tag]
        bps, args = st.bps, st.args
        dist = args.distributions[0]
        slog = logging.getLogger(f"search.{tag}")

        def search_log(msg):
            slog.info(msg)
            if "budget" in msg and " acc " in msg:
                st.budgets.append(msg.strip())

        try:
            slog.info(f"[{bps} bps] searching '{dist}' for accuracy >= {args.target} "
                      f"(platform {args.platform}, start {round(args.min_budget)}, tol {args.tol}, "
                      f"bracket {args.bracket}, interpolate {args.interpolate})")
            if st.sweep.get("grid"):
                self.run_grid(st, slog)
                st.status = "done"
                return
            best = search(dist, self.trainer(st, slog), args, search_log)
            st.best, st.status = best, "done"
            if best is None:
                slog.info(f"[{bps} bps] DONE: target not reached")
            else:
                slog.info(
                    f"[{bps} bps] DONE: budget {round(best['budget'])} widths {best['widths']} "
                    f"acc {best['accuracy']:.4f} ± {best['accuracy_sem'] or 0:.4f} "
                    f"(n={best['n_seeds']}, {best['verdict']}, converged={best['converged']}) "
                    f"FLOPs/base {best['flops_per_base']:.4g}"
                )
        except Exception as e:  # noqa: BLE001
            st.status, st.error = "failed", repr(e)
            slog.exception(f"[{bps} bps] search failed")
        finally:
            with self.lock:
                name = st.sweep["name"]
                if all(s.status != "running" for s in self.searches.values()
                       if s.sweep["name"] == name):
                    self.write_summary(name)
                    log.info("sweep %r finished", name or "(default)")
                if all(s.status != "running" for s in self.searches.values()):
                    self.finish()

    def run_grid(self, st: SearchState, slog: logging.Logger):
        """Probe: every budget of the grid at this speed, all seeds queued at once."""
        sargs, bps, dist = st.args, st.bps, st.args.distributions[0]
        seeds = list(range(int(st.sweep.get("seeds", sargs.min_seeds))))
        budgets = [float(b) for b in st.sweep["grid"][str(bps)]]
        states = {}
        with self.lock:
            for budget in budgets:
                for seed in seeds:
                    job = self._job(sargs, bps, dist, budget, seed)
                    if job.key in self.results:
                        states[budget, seed] = self._cached(job.key)
                    else:
                        if job.key not in self.jobs:
                            self.jobs[job.key] = JobState(job)
                            self.queue.append(job.key)
                        self.jobs[job.key].speculative = False
                        states[budget, seed] = self.jobs[job.key]
        slog.info(f"[{bps} bps] grid probe '{dist}' platform {sargs.platform}: "
                  f"budgets {[round(b) for b in budgets]} x seeds {seeds}")
        for budget in budgets:
            rows = []
            for seed in seeds:
                s = states[budget, seed]
                s.done.wait()
                if s.status == "failed":
                    slog.info(f"  budget {round(budget)} seed {seed} FAILED: {s.error}")
                else:
                    rows.append(s.row)
            if not rows:
                continue
            accs = np.array([r["accuracy"] for r in rows])
            sem = float(accs.std(ddof=1) / np.sqrt(len(accs))) if len(accs) > 1 else float("nan")
            r0 = rows[0]
            res = dict(bps=bps, platform=sargs.platform, distribution=dist, budget=round(budget),
                       widths=" ".join(map(str, r0["widths"])), params=r0["params"],
                       samples_per_base=r0["samples_per_base"],
                       flops_per_base=r0["flops_per_base"], accuracy=float(accs.mean()),
                       accuracy_sem=sem, accuracy_min=float(accs.min()),
                       accuracy_max=float(accs.max()), n_seeds=len(rows))
            st.budgets.append(res)
            slog.info(f"  {dist} budget {round(budget):8d}  widths {r0['widths']!s:28} "
                      f"FLOPs/base {r0['flops_per_base']:10.3g}  acc {res['accuracy']:.4f} "
                      f"sem {sem:.4f} range [{res['accuracy_min']:.4f}, {res['accuracy_max']:.4f}] "
                      f"n={len(rows)}")

    def finish(self):
        log.info("all searches finished; harnesses will be told to exit; "
                 "shutting down in %.0fs", self.args.linger)
        self.finished.set()
        threading.Timer(self.args.linger, lambda: os._exit(0)).start()

    def write_summary(self, sweep=None):
        for sw in self.args.sweeps:
            if sweep is not None and sw["name"] != sweep:
                continue
            if sw.get("grid"):
                self._write_grid(sw)
                continue
            for t in sw["targets"]:
                self._write_summary(sw, t, sorted(
                    (st.bps, st) for st in self.searches.values()
                    if st.target == t and st.sweep["name"] == sw["name"]))

    def _write_grid(self, sw):
        rows = [r for st in sorted(self.searches.values(), key=lambda st: st.bps)
                if st.sweep["name"] == sw["name"] for r in st.budgets]
        path = os.path.join(self.args.run_dir, f"grid_{sw['name']}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0]) if rows else ["bps"])
            w.writeheader()
            w.writerows(rows)
        log.info("grid written to %s", path)

    def _write_summary(self, sw, target, searches):
        """One row per speed. With --interpolate, the sizes are the interpolated compute at
        the target (``*_lo95``/``*_hi95`` its bootstrap interval) and ``lo_*``/``hi_*`` are
        the two straddling models; otherwise they describe the model the search stopped on."""
        a = self.args
        prefix = f"{sw['name']}_" if sw["name"] else ""
        path = os.path.join(a.run_dir,
                            f"summary_{prefix}{sw['distribution']}_t{round(target * 100)}.csv")
        cols = ["bps", "distribution", "target", "budget", "conv_params", "params",
                "samples_per_base", "flops_per_sample", "flops_per_base", "flops_per_base_lo95",
                "flops_per_base_hi95", "accuracy", "accuracy_sem", "n_seeds", "verdict",
                "converged", "bracket_lo", "bracket_hi", "widths",
                "lo_budget", "lo_widths", "lo_accuracy", "lo_sem", "lo_n", "lo_flops_per_base",
                "hi_budget", "hi_widths", "hi_accuracy", "hi_sem", "hi_n", "hi_flops_per_base"]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, cols, restval="")
            w.writeheader()
            for bps, st in searches:
                b = st.best
                row = {"bps": bps, "distribution": sw["distribution"], "target": target}
                if b is None:
                    w.writerow({**row, "budget": st.error or "not reached"})
                    continue
                lo, hi = b["bracket"]
                row.update({k: b.get(k) for k in (
                    "budget", "conv_params", "params", "samples_per_base", "flops_per_sample",
                    "flops_per_base", "accuracy", "accuracy_sem", "n_seeds", "verdict",
                    "converged")})
                row.update(bracket_lo="" if lo is None else round(lo),
                           bracket_hi="" if hi is None else round(hi))
                if b.get("interpolated"):
                    row["flops_per_base_lo95"], row["flops_per_base_hi95"] = b["flops_per_base_ci"]
                    for end in ("lo", "hi"):
                        e = b[end]
                        row.update({f"{end}_budget": round(e["budget"]),
                                    f"{end}_widths": " ".join(map(str, e["widths"])),
                                    f"{end}_accuracy": e["accuracy"],
                                    f"{end}_sem": e["accuracy_sem"], f"{end}_n": e["n_seeds"],
                                    f"{end}_flops_per_base": e["flops_per_base"]})
                else:
                    row["widths"] = " ".join(map(str, b["widths"]))
                w.writerow(row)
        log.info("summary written to %s", path)

    # ---- called from HTTP handlers --------------------------------------

    def register(self, r: Register) -> str:
        with self.lock:
            wid = f"{r.name}-{uuid.uuid4().hex[:6]}"
            now = time.time()
            self.workers[wid] = Worker(wid, r.name, r.host, r.device, now, now)
        log.info("worker %s registered (host %s, device %s)", wid, r.host, r.device)
        return wid

    def _worker(self, wid) -> Worker:
        w = self.workers.get(wid)
        if w is None:
            raise HTTPException(404, f"unknown worker {wid}; register again")
        w.last_seen = time.time()
        return w

    def _slow(self, w: Worker, ref: float | None) -> bool:
        m = w.median_s()
        if m is None or ref is None:
            return w.device in self.args.slow_devices
        return m > self.args.slow_factor * ref

    def _live(self, now):
        return [o for o in self.workers.values()
                if now - o.last_seen < 3 * self.args.poll + 30]

    def _dispatch(self, w: Worker, s: JobState, how: str):
        now = time.time()
        j = s.job
        if how == "backup":
            s.backup = w.id
        else:
            s.status, s.worker, s.started, s.last_beat = "running", w.id, now, now
            s.step = s.loss = None
            s.attempts += 1
        w.current = j.key
        plat = j.protocol.get("platform")
        if (plat, j.bps) in w.loaded:
            w.loaded.remove((plat, j.bps))
        w.loaded = (w.loaded + [(plat, j.bps)])[-2:]
        log.info("dispatch%s %s -> %s: %s%d bps budget %d seed %d (attempt %d, %d queued)",
                 "" if how == "queue" else f" ({how})", j.key, w.id, j.dist + " ",
                 j.bps, round(j.budget), j.seed, s.attempts, len(self.queue))
        return TrainAction(job=j)

    def next(self, wid: str):
        with self.lock:
            w = self._worker(wid)
            if self.finished.is_set():
                return ExitAction(reason="sweep finished")
            now = time.time()
            live = self._live(now)
            meds = [o.median_s() for o in live if o.median_s() is not None]
            ref = min(meds) if meds else None
            slow = self._slow(w, ref)
            pending = [k for k in self.queue if self.jobs[k].status == "pending"]

            # 1. Queued jobs. A slow worker leaves them to idle faster workers.
            take = bool(pending)
            if take and slow:
                idle_fast = sum(1 for o in live if o is not w and o.current is None
                                and not self._slow(o, ref))
                take = len(pending) > idle_fast
            if take:
                # Prefer a job whose data this worker already has loaded, but only among the
                # first few in line, and never past one that has waited --max-wait seconds:
                # otherwise the speeds that happen to be loaded starve every other search.
                key = pending[0]
                if now - self.jobs[key].queued_at < self.args.max_wait:
                    key = next((k for k in pending[:self.args.affinity_window]
                                if (self.jobs[k].job.protocol.get("platform"),
                                    self.jobs[k].job.bps) in w.loaded), key)
                self.queue.remove(key)
                return self._dispatch(w, self.jobs[key], "queue")
            if slow:
                return WaitAction(duration=self.args.poll)

            # 2. Back up a wanted job that a slow worker will take much longer to finish.
            mine = w.median_s() or ref
            for s in self.jobs.values():
                if s.status != "running" or s.speculative or s.backup is not None:
                    continue
                o = self.workers.get(s.worker)
                if o is None or not self._slow(o, ref):
                    continue
                om = o.median_s() or (mine or 0) * self.args.slow_factor
                left = om * (1 - (s.step or 0) / self.args.steps)
                if mine is not None and left > 1.5 * mine:
                    return self._dispatch(w, s, "backup")

            # 3. Train ahead: the next seed an open search may ask for at its budget.
            if self.args.speculate:
                spec = self._speculative_job()
                if spec is not None:
                    return self._dispatch(w, spec, "ahead")
            return WaitAction(duration=self.args.poll)

    def _speculative_job(self) -> JobState | None:
        """A new job for the lowest unseen seed (< --max-seeds) at the budget some search
        is waiting on; the search with fewest jobs already ahead goes first."""
        best = None
        for st in self.searches.values():
            if st.status != "running" or st.want is None:
                continue
            budget, seeds = st.want
            a, dist = st.args, st.args.distributions[0]
            ahead, cand = 0, None
            for seed in range(max(seeds) + 1, a.max_seeds):
                job = self._job(a, st.bps, dist, budget, seed)
                if job.key in self.results or job.key in self.ahead_failed:
                    continue
                js = self.jobs.get(job.key)
                if js is not None:
                    ahead += js.status in ("pending", "running")
                    continue
                cand = job
                break
            if cand is not None and (best is None or ahead < best[0]):
                best = (ahead, cand)
        if best is None:
            return None
        s = JobState(best[1], speculative=True)
        self.jobs[s.job.key] = s
        return s

    def heartbeat(self, h: Heartbeat):
        with self.lock:
            self._worker(h.worker)
            s = self.jobs.get(h.key) if h.key else None
            if s is not None and h.worker in (s.worker, s.backup) and s.status == "running":
                s.last_beat, s.step, s.loss = time.time(), h.step, h.loss

    def submit(self, sub: Submit):
        with self.lock:
            w = self._worker(sub.worker)
            s = self.jobs.get(sub.key)
            if s is None:
                # Trained for an earlier orchestrator (restarted mid-job). Keep it as a
                # cached model; a search that wants it later finds it in self.results.
                if sub.row.get("key") != sub.key:
                    raise HTTPException(400, "row key does not match job key")
                if w.current == sub.key:
                    w.current = None
                if sub.key not in self.results:
                    self.results[sub.key] = sub.row
                    self._append(sub.row)
                    w.completed += 1
                    w.train_s.append(sub.row.get("train_s", 0.0))
                log.info("result %s from %s for a job from before the restart; cached",
                         sub.key, sub.worker)
                return
            if w.current == sub.key:
                w.current = None
            if s.status == "done":
                log.warning("duplicate result for %s from %s ignored", sub.key, sub.worker)
                return
            row = sub.row
            if row.get("key") != sub.key:
                raise HTTPException(400, "row key does not match job key")
            s.status, s.row, s.backup = "done", row, None
            self.results[sub.key] = row
            self._append(row)
            w.completed += 1
            w.train_s.append(row.get("train_s", 0.0))
            self.trained_here += 1
            s.done.set()
        log.info("result %s from %s: %d bps budget %d seed %d acc %.4f (train %.0fs on %s)",
                 sub.key, sub.worker, row["bps"], row["budget"], row["seed"], row["accuracy"],
                 row.get("train_s", 0.0), row.get("device", "?"))

    def fail(self, f: Fail):
        with self.lock:
            w = self._worker(f.worker)
            if w.current == f.key:
                w.current = None
            s = self.jobs.get(f.key)
            if s is None or s.status != "running":
                return
            if s.speculative:
                self.ahead_failed.add(s.job.key)
                self._requeue(s, f"failed on {f.worker}: {f.error}")  # drops it
                return
            if s.backup is not None:
                if f.worker == s.backup:
                    s.backup = None
                else:
                    s.worker, s.backup = s.backup, None
                log.warning("job %s failed on %s; its other copy carries on", f.key, f.worker)
                return
            s.error = f.error
            if s.attempts >= self.args.max_attempts:
                s.status = "failed"
                s.done.set()
                log.error("job %s failed %d times, giving up: %s", f.key, s.attempts, f.error)
            else:
                self._requeue(s, f"failed on {f.worker}: {f.error}")

    def cancel(self, c: Cancel):
        with self.lock:
            w = self._worker(c.worker)
            if w.current == c.key:
                w.current = None
            s = self.jobs.get(c.key)
            if s is not None and s.backup == c.worker:
                s.backup = None
                return
            if s is not None and s.status == "running" and s.worker == c.worker and s.backup:
                s.worker, s.backup = s.backup, None  # the backup carries on alone
                return
            if s is not None and s.status == "running" and s.worker == c.worker:
                s.attempts -= 1  # not the job's fault
                self._requeue(s, f"cancelled by {c.worker}")

    def _requeue(self, s: JobState, why: str):
        s.status, s.worker, s.backup = "pending", None, None
        s.queued_at = 0.0  # a requeued job goes first
        if s.speculative:  # nobody asked for it yet; forget it
            del self.jobs[s.job.key]
            log.info("dropped train-ahead job %s (%s)", s.job.key, why)
            return
        self.queue.appendleft(s.job.key)  # front: someone is waiting on it
        log.warning("requeued %s (%s)", s.job.key, why)

    # ---- background ------------------------------------------------------

    def reap(self):
        """Requeue jobs whose worker stopped sending heartbeats."""
        while not self.finished.wait(15):
            now = time.time()
            with self.lock:
                for s in self.jobs.values():
                    if s.status == "running" and now - s.last_beat > self.args.lease:
                        w = self.workers.get(s.worker)
                        if w is not None and w.current == s.job.key:
                            w.current = None
                        self._requeue(s, f"no heartbeat from {s.worker} for {now - s.last_beat:.0f}s")

    def status(self) -> dict:
        now = time.time()
        with self.lock:
            counts = {}
            for s in self.jobs.values():
                counts[s.status] = counts.get(s.status, 0) + 1
            workers = []
            for w in self.workers.values():
                cur = self.jobs.get(w.current) if w.current else None
                workers.append({
                    "id": w.id, "host": w.host, "device": w.device,
                    "idle_s": round(now - w.last_seen),
                    "completed": w.completed,
                    "mean_train_s": round(sum(w.train_s) / len(w.train_s)) if w.train_s else None,
                    "job": None if cur is None else {
                        "key": cur.job.key, "bps": cur.job.bps, "budget": round(cur.job.budget),
                        "seed": cur.job.seed, "step": cur.step,
                        "loss": None if cur.loss is None else round(cur.loss, 3),
                        "running_s": round(now - cur.started),
                        "ahead": cur.speculative,
                        "dist": cur.job.dist,
                        "platform": cur.job.protocol.get("platform"),
                    },
                })
            return {
                "uptime_s": round(now - self.started),
                "trained_this_run": self.trained_here,
                "jobs": counts,
                "queued": len(self.queue),
                "workers": workers,
                "searches": {
                    b: {"status": st.status, "budgets_measured": len(st.budgets),
                        "last": st.budgets[-1] if st.budgets else None,
                        "result": None if st.best is None else {
                            k: st.best[k] for k in ("budget", "widths", "accuracy",
                                                    "accuracy_sem", "n_seeds", "verdict",
                                                    "converged", "flops_per_base")},
                        "error": st.error,
                        "waiting_on": None if st.want is None else
                            {"budget": round(st.want[0]), "seeds": st.want[1]}}
                    for b, st in self.searches.items()
                },
            }

    def report(self):
        """One status line every --status-every seconds."""
        while not self.finished.wait(self.args.status_every):
            st = self.status()
            ws = "; ".join(
                f"{w['id']}[{w['device']}] "
                + (f"{w['job']['bps']}bps b{w['job']['budget']} s{w['job']['seed']} "
                   f"step {w['job']['step'] or 0}/{self.args.steps}" if w["job"] else "idle")
                + f" done={w['completed']}"
                + (f" ~{w['mean_train_s'] / 60:.1f}min/model" if w["mean_train_s"] else "")
                for w in st["workers"]
            ) or "no workers"
            ss = " ".join(f"{b}:{v['status'][:4]}/{v['budgets_measured']}b"
                          for b, v in st["searches"].items())
            log.info("STATUS jobs %s queued %d | %s | searches %s",
                     st["jobs"], st["queued"], ws, ss)


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def make_app(orch: Orchestrator) -> FastAPI:
    app = FastAPI(title="sweep orchestrator")

    @app.post("/register")
    def register(r: Register):
        return {"worker": orch.register(r)}

    @app.get("/next", response_model=Action)
    def next_(worker: str):
        return orch.next(worker)

    @app.post("/heartbeat")
    def heartbeat(h: Heartbeat):
        orch.heartbeat(h)
        return {"ok": True}

    @app.post("/submit")
    def submit(s: Submit):
        orch.submit(s)
        return {"ok": True}

    @app.post("/fail")
    def fail(f: Fail):
        orch.fail(f)
        return {"ok": True}

    @app.post("/cancel")
    def cancel(c: Cancel):
        orch.cancel(c)
        return {"ok": True}

    @app.get("/status")
    def status():
        return orch.status()

    return app


def sweep_bps(sw: dict, args) -> list[int]:
    """Speeds a sweep covers: its grid's for a probe, else --bps."""
    return sorted(int(b) for b in sw["grid"]) if sw.get("grid") else list(args.bps)


def search_tag(target: float, bps: int, targets, sweep: str = "") -> str:
    tag = str(bps) if len(targets) == 1 else f"{round(target * 100)}@{bps}"
    return f"{sweep}:{tag}" if sweep else tag


def search_args(args, sw: dict, target: float, bps: int):
    """The options one search runs with: the global ones plus its sweep's settings."""
    a = copy.copy(args)
    a.distributions = [sw["distribution"]]
    a.platform = sw["platform"]
    for k, v in sw.get("protocol", {}).items():  # per-sweep protocol overrides, e.g. steps
        if k not in PROTOCOL:
            raise ValueError(f"sweep {sw['name']!r}: {k!r} is not a protocol option")
        setattr(a, k, v)
    a.target = target
    start = sw["start"]
    a.min_budget = start.get((round(target * 100), bps), start.get((None, bps), args.min_budget))
    return a


def setup_logging(run_dir: str, tags):
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)-10s %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(os.path.join(run_dir, "orchestrator.log"))):
        h.setFormatter(fmt)
        root.addHandler(h)
    for tag in tags:  # each search's own plain log: 250bps.log, t87_250bps.log, r10_250bps.log
        sweep, _, t = tag.rpartition(":")
        name = f"{t}bps.log" if "@" not in t else "t{}_{}bps.log".format(*t.split("@"))
        name = f"{sweep}_{name}" if sweep else name
        h = logging.FileHandler(os.path.join(run_dir, name))
        h.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logging.getLogger(f"search.{tag}").addHandler(h)
    # uvicorn's per-request access log would drown the useful lines
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)


def parse_start(s: str) -> dict[tuple[int | None, int], float]:
    """``250=3500,87@250=1500`` -> {(None, 250): 3500, (87, 250): 1500}; a ``<pct>@`` prefix
    applies to one target only."""
    out = {}
    for part in filter(None, s.split(",")):
        where, budget = part.split("=")
        pct, _, bps = where.rpartition("@")
        out[(int(pct) if pct else None, int(bps))] = float(budget)
    return out


def main(argv=None):
    p = build_parser()
    p.description = __doc__
    p.formatter_class = argparse.RawDescriptionHelpFormatter
    g = p.add_argument_group("orchestrator")
    g.add_argument("--run-dir", default="results/v3")
    g.add_argument("--start", type=parse_start, default={},
                   help="per-speed starting budget, e.g. 250=3500,300=3500 (else --min-budget); "
                        "prefix <pct>@ for one target only, e.g. 82@250=900")
    g.add_argument("--targets", type=float, nargs="+", default=None,
                   help="search several target accuracies at once (default: --target); "
                        "models are shared between them")
    g.add_argument("--reuse", nargs="*", default=[],
                   help="other results files whose models count as already trained")
    g.add_argument("--host", default="127.0.0.1")
    g.add_argument("--port", type=int, default=8415)
    g.add_argument("--plan", default=None,
                   help="JSON list of sweeps run together: {name, distribution, targets, "
                        "platform, start}; replaces --distributions/--targets/--platform/--start")
    g.add_argument("--slow-devices", nargs="*", default=["mps"],
                   help="treated as slow until they have train times")
    g.add_argument("--slow-factor", type=float, default=2.0,
                   help="a worker is slow when its median train time is this many times the "
                        "fastest worker's")
    g.add_argument("--affinity-window", type=int, default=5,
                   help="how far down the queue to look for a job whose data a worker has loaded")
    g.add_argument("--max-wait", type=float, default=600,
                   help="a job queued this many seconds is dispatched next, whatever is loaded")
    g.add_argument("--no-speculate", dest="speculate", action="store_false",
                   help="don't train seeds ahead of the searches' requests")
    g.add_argument("--lease", type=float, default=300,
                   help="requeue a job after this many seconds without a heartbeat")
    g.add_argument("--max-attempts", type=int, default=3)
    g.add_argument("--poll", type=float, default=15, help="seconds an idle harness waits")
    g.add_argument("--status-every", type=float, default=300)
    g.add_argument("--linger", type=float, default=600,
                   help="seconds to keep serving after the sweep ends (to tell harnesses to exit)")
    p.set_defaults(seed_batch=2, out=None, bps=[250, 300, 350, 400, 450])
    args = p.parse_args(argv)
    if args.plan is None and len(args.distributions) != 1:
        p.error("give exactly one --distributions")
    os.makedirs(args.run_dir, exist_ok=True)
    args.out = args.out or os.path.join(args.run_dir, "sweep.jsonl")
    args.device = None  # chosen by each harness

    if args.targets is None:
        args.targets = [args.target]
    if args.plan:
        with open(args.plan) as fh:
            args.sweeps = json.load(fh)
        for sw in args.sweeps:
            sw.setdefault("platform", args.platform)
            sw["start"] = parse_start(sw.get("start", ""))
        if len({sw["name"] for sw in args.sweeps}) != len(args.sweeps) or not all(
                sw["name"] for sw in args.sweeps):
            p.error("--plan sweeps need distinct, non-empty names")
    else:
        args.sweeps = [dict(name="", distribution=args.distributions[0], targets=args.targets,
                            platform=args.platform, start=args.start)]
    setup_logging(args.run_dir, [search_tag(t, b, sw["targets"], sw["name"])
                                 for sw in args.sweeps for t in sw["targets"]
                                 for b in sweep_bps(sw, args)])
    log.info("orchestrator starting: %s", " ".join(sys.argv[1:] if argv is None else argv))
    orch = Orchestrator(args)
    for tag in orch.searches:
        threading.Thread(target=orch.run_search, args=(tag,), name=f"search-{tag}",
                         daemon=True).start()
    threading.Thread(target=orch.reap, name="reaper", daemon=True).start()
    threading.Thread(target=orch.report, name="status", daemon=True).start()
    uvicorn.run(make_app(orch), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
