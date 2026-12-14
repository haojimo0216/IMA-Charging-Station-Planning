"""
sim_single.py — One-shot simulation entrypoint (stub)

This repository contains ONLY the optimisation algorithms (IMA + baselines)
proposed in our paper. The traffic simulation engine is NOT included here.

To run the algorithms, implement sim_single.work() with this signature:
    work(pars: dict) -> tuple[dict, float]
  Returns (wait_time_dict, sum_travel_time).

For the simulator used in our paper, see README Attribution (V2Sim + SUMO).
"""


def work(pars=None, clntID=-1, q=None, alt=None):
    raise NotImplementedError(
        "The traffic simulation engine is not included in this repository.\n"
        "Please implement sim_single.work() — see README Attribution section\n"
        "for the V2Sim-based simulator used in our paper."
    )
