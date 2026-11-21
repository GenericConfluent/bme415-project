"""
This script runs a webserver to coordinate dispatching model training across
multiple machines, to speedup training by a factor of however many machines are
connected.
"""

import os

from fastapi import FastAPI
from typing import Annotated, Union, Literal, List
from pydantic import BaseModel, Field

OUT_DIR = "results/v3"
OUT = os.path.join(OUT_DIR, "data.jsonl")

# Why? This can be easily hit, it is cheaper to compute than 0.95 and is
# attainable even when the distribution of paramters through the convolutional
# layers is not ideal.
V1_ACCURACY = 0.93
V1_LINEAR_NEG = {250: 8000, 300: 8000, 350: 12338, 400: 19027, 450: 29344}
V1_400 = {"linear_neg": 19027, "normal": 11314, "linear_pos": 8000}
V1_BPS = range(250, 500, 50)

class ModelConfig(BaseModel):
    bps: int
    params: int
    distr: List[float]

class WaitAction(BaseModel):
    action: Literal["wait"]
    duration: float

class TrainAction(BaseModel):
    action: Literal["train"]
    config: ModelConfig

Action = Annotated[Union[WaitAction, TrainAction], Field(discriminator="action")]

class OrchestratorController:
    def __init__(self):
        self.active_jobs = []
        self.model_config = None


app = FastAPI()

@app.get("/next")
def next():
    """
    An idle harness will poll this endpoint and will get one of the following:
        {action: "wait", duration: "<seconds>"}
        {action: "train", config: "<model-config>" }
    It would be nicer if this was Rust, but alas.
    """
    pass


@app.post("/submit")
def submit():
    """
    A finished harness will submit the single datapoint through this endpoint.
    """
    pass

@app.post("/cancel")
    """
    A harness shutting down should register a method to cancel any jobs it took
    via `atexit`.
    """


def main():
    os.makedirs(OUT_DIR)
    results = {}
    for bps in V1_BPS:
        results[bps] = dispatch()
