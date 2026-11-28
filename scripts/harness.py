# CITE: AI
"""A worker that trains the models the orchestrator (scripts/orchestrator.py) asks for.

Run one per machine. It needs this repo, its venv and the per-speed caches in
``data/cache`` (chunks_*.npz and valid_*.pkl); it never touches the raw data.

    .venv/bin/python scripts/harness.py --orch-addr http://127.0.0.1:8415

The device is cuda, else mps (Apple Silicon, via basecaller.crf_torch's Metal
kernels), else cpu; override with --device.

While training it sends a heartbeat (with the current step) every --beat seconds,
so the orchestrator can show progress and requeue the job if this machine dies.
On exit (Ctrl-C, SIGTERM, crash) it hands its current job back. Every result is
also appended to a local backup file before it is submitted, and submission is
retried until the orchestrator accepts it.
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import traceback
from collections import OrderedDict

import requests
from pydantic import TypeAdapter

sys.path.insert(0, os.path.dirname(__file__))
from orchestrator import Action, Job  # noqa: E402

from basecaller.sweep import parse_args, prepare, train_seed, trial_key  # noqa: E402

log = logging.getLogger("harness")
ACTION = TypeAdapter(Action)


class Harness:
    def __init__(self, opts):
        self.opts = opts
        self.addr = opts.orch_addr.rstrip("/")
        self.http = requests.Session()
        self.worker: str | None = None
        self.job: Job | None = None
        self.step: int | None = None
        self.loss: float | None = None
        self.data: OrderedDict[int, tuple] = OrderedDict()  # bps -> (chunks, valid, spb)
        self.stop = threading.Event()
        self.base_args = parse_args(["--cache-dir", opts.cache_dir]
                                    + (["--device", opts.device] if opts.device else []))
        os.makedirs(os.path.dirname(opts.backup) or ".", exist_ok=True)

    # ---- HTTP with retries -------------------------------------------------

    def call(self, method, path, *, retry=True, **kw):
        delay = 2.0
        while True:
            try:
                r = self.http.request(method, self.addr + path, timeout=30, **kw)
                if r.status_code == 404 and "register again" in r.text:
                    log.warning("orchestrator does not know this worker; re-registering")
                    self.register()
                    if "json" in kw and "worker" in kw["json"]:
                        kw["json"]["worker"] = self.worker
                    if "params" in kw and "worker" in kw["params"]:
                        kw["params"]["worker"] = self.worker
                    continue
                r.raise_for_status()
                return r
            except requests.RequestException as e:
                if not retry or self.stop.is_set():
                    raise
                log.warning("%s %s failed (%s); retrying in %.0fs", method, path, e, delay)
                time.sleep(delay)
                delay = min(delay * 2, 120)

    def register(self):
        r = self.http.post(self.addr + "/register", timeout=30, json={
            "name": self.opts.name, "host": socket.gethostname(),
            "device": self.base_args.device,
        })
        r.raise_for_status()
        self.worker = r.json()["worker"]
        log.info("registered as %s (device %s)", self.worker, self.base_args.device)

    # ---- lifecycle ---------------------------------------------------------

    def beat(self):
        while not self.stop.wait(self.opts.beat):
            job = self.job
            try:
                self.call("POST", "/heartbeat", retry=False, json={
                    "worker": self.worker, "key": job.key if job else None,
                    "step": self.step, "loss": self.loss})
            except requests.RequestException as e:
                log.warning("heartbeat failed: %s", e)

    def give_back(self):
        """Hand the current job back so another worker can take it at once."""
        job = self.job
        if job is None or self.worker is None:
            return
        try:
            self.http.post(self.addr + "/cancel", timeout=10,
                           json={"worker": self.worker, "key": job.key})
            log.info("handed job %s back to the orchestrator", job.key)
        except requests.RequestException as e:
            log.warning("could not hand job back (%s); it will be requeued after its lease", e)
        self.job = None

    def load(self, bps, args):
        # Keyed by platform too: one orchestrator can mix R9 and R10 sweeps.
        k = (args.platform, bps)
        if k in self.data:
            self.data.move_to_end(k)
        else:
            while len(self.data) >= self.opts.keep_speeds:
                old, _ = self.data.popitem(last=False)
                log.info("dropping cached data for %s %d bps", *old)
            self.data[k] = prepare(bps, args, log=log.info)
        return self.data[k]

    def train(self, job: Job) -> dict:
        args = parse_args(["--cache-dir", self.opts.cache_dir, "--device", self.base_args.device])
        for k, v in job.protocol.items():
            setattr(args, k, v)
        key = trial_key(job.bps, job.dist, job.budget, job.seed, args)
        if key != job.key:
            raise RuntimeError(f"key mismatch: job {job.key}, computed here {key} "
                               "(code or protocol differs between machines)")
        chunks, valid, spb = self.load(job.bps, args)
        t0 = time.time()

        def progress(step, loss):
            self.step, self.loss = step, loss
            if step % self.opts.log_every == 0:
                el = time.time() - t0
                log.info("  step %d/%d loss %.3f (%.0fs, ~%.0fs left)", step, args.steps, loss,
                         el, el / step * (args.steps - step))

        row = train_seed(job.bps, job.dist, job.budget, job.seed, chunks, valid, spb, args,
                         None, None, progress=progress)
        row["worker"] = self.worker
        row["platform"] = args.platform
        return row

    def run(self):
        self.register()
        threading.Thread(target=self.beat, daemon=True, name="heartbeat").start()
        while not self.stop.is_set():
            action = ACTION.validate_json(
                self.call("GET", "/next", params={"worker": self.worker}).text)
            if action.action == "exit":
                log.info("orchestrator says exit: %s", action.reason)
                return
            if action.action == "wait":
                self.stop.wait(action.duration)
                continue
            job = action.job
            self.job, self.step, self.loss = job, 0, None
            log.info("job %s: %d bps, %s, budget %d, seed %d", job.key, job.bps, job.dist,
                     round(job.budget), job.seed)
            started = time.time()
            try:
                row = self.train(job)
            except Exception as e:  # noqa: BLE001
                log.error("job %s failed:\n%s", job.key, traceback.format_exc())
                self.call("POST", "/fail", json={"worker": self.worker, "key": job.key,
                                                 "error": f"{type(e).__name__}: {e}"})
                self.job = None
                continue
            with open(self.opts.backup, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            self.call("POST", "/submit", json={"worker": self.worker, "key": job.key, "row": row})
            log.info("job %s done: acc %.4f, train %.0fs, total %.0fs", job.key, row["accuracy"],
                     row["train_s"], time.time() - started)
            self.job = None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--orch-addr", default="http://127.0.0.1:8415",
                   help="orchestrator URL (remote machines: tunnel it over SSH)")
    p.add_argument("--name", default=socket.gethostname().split(".")[0])
    p.add_argument("--device", default=None, help="cuda | mps | cpu (default: best available)")
    p.add_argument("--cache-dir", default="data/cache")
    p.add_argument("--backup", default=None,
                   help="local JSONL copy of every result (default results/harness_<name>.jsonl)")
    p.add_argument("--keep-speeds", type=int, default=2,
                   help="speeds whose training data stay in memory at once")
    p.add_argument("--beat", type=float, default=30, help="heartbeat interval, seconds")
    p.add_argument("--log-every", type=int, default=500, help="log training every N steps")
    p.add_argument("--log-file", default=None)
    opts = p.parse_args()
    opts.backup = opts.backup or f"results/harness_{opts.name}.jsonl"

    handlers = [logging.StreamHandler(sys.stdout)]
    if opts.log_file:
        os.makedirs(os.path.dirname(opts.log_file) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(opts.log_file))
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S")

    h = Harness(opts)
    atexit.register(h.give_back)

    def on_signal(signum, _frame):
        log.info("signal %d: stopping", signum)
        h.stop.set()
        h.give_back()
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    h.run()


if __name__ == "__main__":
    main()
