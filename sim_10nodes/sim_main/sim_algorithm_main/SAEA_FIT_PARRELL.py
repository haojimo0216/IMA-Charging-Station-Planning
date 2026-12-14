"""
SAEA_FIT_PARRELL.py — Fitness wrapper stub (parallel evaluation)

This module originally wrapped the traffic simulator to evaluate individual
solutions in parallel via ProcessPoolExecutor. The simulator engine is NOT
included in this repository.

See sim_single.py for the simulator interface you must implement.
See the README Attribution section for the simulator used in our paper.
"""

import numpy as np
import parameter_manager_10node as para

VALUE_OF_WAIT_TIME = para.VALUE_OF_WAIT_TIME
VALUE_OF_TRAVEL_TIME = para.VALUE_OF_TRAVEL_TIME
VALUE_OF_TIME = para.VALUE_OF_TIME
INVEST_ALPHA = para.INVEST_ALPHA
COST_STATION_DAY = para.COST_STATION_DAY
COST_PILE_FCS_DAY = para.COST_PILE_FCS_DAY


def fitness(args, individual, ind_index):
    """Evaluate one individual using the simulator."""
    raise NotImplementedError(
        "Simulator not included. Implement sim_single.work() or plug in your own "
        "traffic simulator — see README Attribution section."
    )


class FitnessEVCL:
    """Fitness evaluator for evolutionary search (parallel mode)."""

    def __init__(self, args_input):
        self.population_1 = []
        self.min_piles = args_input.min_piles
        self.max_piles = args_input.max_piles
        self.vehcount = args_input.vehcount
        self.randomize_pbuy = args_input.randomize_pbuy
        self.candidate_cs_num = args_input.candidate_cs_num
        self.candidate_cs_names = args_input.candidate_cs_names
        self.selected_cs_names = args_input.selected_cs_names
        self.selected_cs_piles = args_input.selected_cs_piles
        self.plan_cs_num = self.candidate_cs_num - len(self.selected_cs_names)
        self.max_build = args_input.max_build
        self.min_stations = args_input.min_stations
        self.seed = args_input.seed
        self.index_ind = 0
        self.max_workers = args_input.max_workers
        self.seed_num = args_input.seed_num
        self.sim_day = args_input.sim_day
        self.sim_time = args_input.sim_time
        self.sim_length = args_input.sim_length
        self.d_path = args_input.d_path
        self.cs_piles_rank = args_input.cs_piles_rank
        self.o_path = args_input.o_path
        self.log = args_input.log
        self.btime = args_input.btime
        self.time_limit = args_input.time_limit
        self.run_name = args_input.run_name
        self.iteration = 0
        self.ind_index = 0

    def evaluate(self, individual, *args, **kwargs):
        raise NotImplementedError(
            "Simulator not included. Implement sim_single.work() or plug in your own "
            "traffic simulator — see README Attribution section."
        )
