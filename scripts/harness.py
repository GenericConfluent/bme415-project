"""
A harness that will look to the orchestrator to recieve instructions on
which model it should train.
"""

import argparse
import atexit
import time

import orchestrator
import requests
from orchestrator import ModelConfig, TrainAction, WaitAction
from pydantic import TypeAdapter

from basecaller.sweep import Datum, train_seed

active_job = None
orch_addr = ""
Action = TypeAdapter(orchestrator.Action)


def next() -> orchestrator.Action:
    response = requests.get(orch_addr + "/next")
    action = Action.validate_json(response.text)
    return action


def submit():
    pass


def cancel():
    if active_job is None:
        return
    requests.post("")


atexit.register(cancel)


def train(model_config: ModelConfig):
    datum = train_seed(
        model_config.bps,
        model_config.distr,
        model_config.params,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--orch-addr", type=str, help="The location of the orchestrator on the network."
    )
    args = p.parse_args()
    global orch_addr
    orch_addr = args.orch_addr

    while True:
        task = next()
        if task.action == "sleep":
            time.sleep(task.duration)
        elif task.action == "train":
            model_config = ModelConfig.model_validate_json(task.model_config)
            train(model_config)
        else:
            print(f"Unexpected Action: {task.action}")


if __name__ == "__main__":
    main()
