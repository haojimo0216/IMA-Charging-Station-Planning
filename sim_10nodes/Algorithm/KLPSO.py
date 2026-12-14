import argparse
import csv
import datetime
import os
import time
from klm_fnn import KLM_FNN
import numpy as np
import math, sys
import random
from concurrent.futures import ProcessPoolExecutor

import  IMA_10node.sim_10nodes.sim_main. sim_algorithm_main. sim_single as sim_single
from IMA_10node.path_manager import CASE_10nodes, BASE_DIR, LOG_FIT_DIR_10, LOG_DIR_10
import IMA_10node.parameter_manager_10node as PARA
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise ValueError(f"Invalid boolean value: {v}")
# ---------- Fitness function ----------
def fitness(args, individual, ind_index):
    y, n = individual

    plan_csname = [name for name, d in zip(args.candidate_cs_names, y) if d != 0]
    plan_cspiles = [num for num in n if num != 0]
    randomize_pbuy = args.randomize_pbuy
    cmd_str = args.build_fcs_cmd(plan_cspiles, plan_csname, randomize_pbuy)

    seed = [args.seed + i for i in range(args.seed_num)]
    opath = os.path.join(args.o_path, f"{args.run_name}{args.iteration}", f"individual_{ind_index}")
    loglist = ""
    fitness_list_1 = []
    for u in seed:
        cmd_veh = args.build_veh_cmd(u)
        print(cmd_str)
        print(cmd_veh)
        info = opath, u, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, plan_csname
        fit = args.get_one_fitness(info)
        fitness_list_1.append(fit)
    fitness = float(np.average(fitness_list_1))
    # cost = args.compute_cost(n)
    # if cost > BUDGET:
    #     fitness = fitness - args.penalty_func(cost)
    return (fitness, ind_index)



# def get_fitness_all_individual_parallel(args, max_workers):
#     # Prepare arguments for each individual
#     args_process = [[individual, index] for index, individual in enumerate(args.population)]
#     with ProcessPoolExecutor(max_workers=max_workers) as executor:
#         individual_fitness_list = list(executor.map(fitness, args, args_process))
#     return individual_fitness_list


class FitnessEVCL:
    def __init__(self, args_input):
        self.max_iter = PARA.MAX_ITRA_OUTER
        self.early_stopping_patience = args_input.early_stopping_patience
        self.seed_generate_individual = args_input.seed
        self.roulette_selection = False
        self.vehcount = args_input.vehcount
        self.sim_time = args_input.sim_time
        self.randomize_pbuy = args_input.randomize_pbuy
        self.is_best_flag = False
        self.progress = []
        self.seed_num = args_input.seed_num

        self.candidate_cs_num = args_input.candidate_cs_num  # number of candidate stations
        self.candidate_cs_names = args_input.candidate_cs_names  # candidate station names
        self.selected_cs_names = args_input.selected_cs_names  # existing station names
        self.selected_cs_piles = args_input.selected_cs_piles
        self.plan_cs_num = self.candidate_cs_num - len(self.selected_cs_names)
        self.max_piles = args_input.max_piles  # max chargers per station
        self.min_piles = args_input.min_piles  # min chargers per station
        self.max_build = args_input.max_build  # max number of stations to build
        self.max_evaluations = args_input.max_evaluations

        self.iterations = args_input.iterations
        self.population_size = args_input.population_size
        self.seed = args_input.seed
        self.elites_radio = args_input.elites_radio
        self.elites_num = int(self.elites_radio * self.population_size)
        if self.elites_num == 0:
            self.elites_num = 1
        self.index_ind = 0
        self.sim_day = args_input.sim_day
        self.sim_length = args_input.sim_length

        self.d_path = args_input.d_path
        self.o_path = args_input.o_path
        self.max_workers = args_input.max_workers
        self.log = args_input.log
        self.btime = args_input.btime
        self.time_limit = args_input.time_limit

        self.run_name = args_input.run_name
        self.fitness_file = ""
        self.fitness_file_total = ""

        self.evaluation_count = 0
        self.parallel_simulation_seconds = 0.0
        self.archive_fitness = []
        self.archive = []
        self.dim = self.candidate_cs_num * 2
        self.pop_size = PARA.POPULATION_SIZE_KLPSO
        self.max_evaluations = args_input.max_evaluations

        self.individuals = []
        self.X = []
        self.V = []

        for _ in range(self.pop_size):
            ind = self.generate_individual()
            self.individuals.append(ind)

            y, n = ind
            x_vec = np.array(y + n, dtype=float)
            self.X.append(x_vec)
            self.V.append(np.zeros_like(x_vec))

        self.X = np.array(self.X)
        self.V = np.array(self.V)
        N = PARA.DIM
        rank_min = PARA.PILE_RANK_ENCODE[0]
        rank_max = PARA.PILE_RANK_ENCODE[-1]
        pile_min = 0
        pile_max = PARA.MAX_PILES

        self.lb = np.hstack([np.full(N, rank_min), np.full(N, pile_min)])
        self.ub = np.hstack([np.full(N, rank_max), np.full(N, pile_max)])

        self.P_best = self.X.copy()
        self.P_best_fit = np.full(self.pop_size, np.inf)
        self.G_best_fit = -float('inf')
        self.G_best = None
        self.history = []
        self.iteration = 0
        self.best_history = []

        # Knowledge Learning Model (TEVC 2025)
        self.klm = KLM_FNN(self.dim, learning_rate=0.01)
        self.lr_prob = 0.2  # probability to utilize knowledge

        # =====================================
        # log system
        # =====================================

        self.generation_best_history = []

        self.result_path = os.path.join(
            LOG_FIT_DIR_10,
            f"veh{self.vehcount}_max_eva{self.max_evaluations}",
            "Baseline",
            "KLPSO",
            f"KLPSO_veh{self.vehcount}_max_eva{self.max_evaluations}_seed{self.seed}"
        )

        os.makedirs(
            self.result_path,
            exist_ok=True
        )

        timestamp = datetime.datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        self.log_file = os.path.join(
            self.result_path,
            f"KLPSO_seed{self.seed}_{timestamp}.csv"
        )

        # initialize csv
        with open(self.log_file, 'w') as f:

            f.write(
                "generation,"
                "evaluation_count,"
                "generation_best,"
                "history_best,"
                "best_solution\n"
            )

    def repair_solution(self, individual):
        """
        Repair individual to strictly satisfy cost < budget (hard constraint).

        :param individual: Encoded tuple  (y, n)
        :param budget:     Upper cost bound (e.g. PARA.BUDGET)
        :param calc_cost:  Cost function callable
        """
        bin_part, num_part = individual
        num_arr = np.array(num_part).copy()
        bin_arr = np.array(bin_part).copy()
        current_cost = self.compute_cost(num_arr)

        if current_cost <= PARA.BUDGET:
            return bin_arr.tolist(), num_arr.tolist()

        max_iter = 100
        for _ in range(max_iter):
            if current_cost <= PARA.BUDGET:
                break
            num_arr = (num_arr * 0.94).astype(np.int32)
            num_arr = np.maximum(num_arr, self.min_piles)
            current_cost = self.compute_cost(num_arr)

        return bin_arr.tolist(), num_arr.tolist()


    def generate_individual(self):
        self.seed_generate_individual = self.seed_generate_individual + 1
        random.seed(self.seed_generate_individual)

        min_station = 1
        max_station = int(self.candidate_cs_num)
        one_num = random.randint(min_station, max_station)

        y = [0] * self.candidate_cs_num
        for i in random.sample(range(self.candidate_cs_num), one_num): y[i] = 1
        n = [random.randint(self.min_piles, self.max_piles) if y[i] == 1 else 0 for i in range(self.plan_cs_num)]
        for i, name in enumerate(self.selected_cs_names):
            y.insert(name - 1, 1)
            n.insert(name - 1, self.selected_cs_piles[i])
        assert len(y) == self.candidate_cs_num
        (y, n) = self.repair((y, n))
        return self.repair(self.repair_solution((y, n)))


    def repair(self, individual):
        y, n = individual
        for i in range(self.candidate_cs_num):
            if y[i] != 0 and y[i] != 1:
                y[i] = 1

        if sum(y) > self.max_build:
            ones = [i for i, v in enumerate(y) if v == 1]
            for j in random.sample(ones, sum(y) - self.max_build):
                y[j], n[j] = 0, 0
        for i in range(self.candidate_cs_num):
            if y[i] == 0:
                n[i] = 0
            else:
                n[i] = max(self.min_piles, min(n[i], self.max_piles))
        for i, name in enumerate(self.selected_cs_names):
            if y[name - 1] == 0 or n[name - 1] != self.selected_cs_piles[i]:
                y[name - 1] = 1
                n[name - 1] = self.selected_cs_piles[i]
        if sum(y) == 0:
            y = [0] * self.candidate_cs_num
            n = [0] * self.candidate_cs_num
            for i in random.sample(range(self.candidate_cs_num), 1):
                y[i] = 1
                n[i] = 20
        return (y, n)

    def initial_population(self):
        return [self.generate_individual() for _ in range(self.population_size)]

    def build_fcs_cmd(self, cspiles, csname, randomize_pbuy):
        slots_str = ",".join(map(str, cspiles))
        names_str = ",".join(csname)
        sys.stdout = sys.__stdout__

        return f"-slots_list {slots_str} -cs-names {names_str} -seed {self.seed} -randomize-pbuy {randomize_pbuy}"

    def build_veh_cmd(self, seed):
        return f"-n {self.vehcount} -day {self.sim_day} -seed {seed} -v 0 -mode auto"

    def check_dict(self, fit_dict, individual):
        if fit_dict.get(f"{individual}") is None:
            return False
        else:
            return True

    def penalty_func(self, cost, alpha=1.0):
        violation = max(0, cost - PARA.BUDGET)
        return alpha * violation ** 2

    def compute_cost(self, x):
        cost = 0
        for v in x:
            if v != 0:
                cost += PARA.COST_3 + v * PARA.COST_4
        return cost


    def get_one_fitness(self, info):
        opath, seed, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, plan_name_list = info

        # new_path = os.path.join(opath, f"seed{seed}")
        dict_run = {"d": self.d_path, "b": self.btime, "l": self.sim_length, "o": opath, "seed": seed,
                    "log": loglist,
                    "e": self.sim_time,
                    "gen-fcs": cmd_str, "gen-veh": cmd_veh}
        wait_time_dict, sum_travel_time = sim_single.work(dict_run)
        sys.stdout = sys.__stdout__
        print(wait_time_dict)
        csname = wait_time_dict.keys()
        index_result = {}
        sum_wait_time_1 = 0

        for element in csname:
            # indices = [idx for idx, val in enumerate(plan_csname) if val == element]
            sys.stdout = sys.__stdout__
            # print(f"{element}| wait time:{wait_time_dict[element][0]} min")
            sum_wait_time_1 += wait_time_dict[element][0]
        sys.stdout = sys.__stdout__

        invest_station_cost_plan = PARA.COST_STATION_DAY * (len(plan_csname)) * self.sim_day
        invest_piles_cost_plan = PARA.COST_PILE_FCS_DAY * sum(plan_cspiles) * self.sim_day
        fitness_invest_plan = invest_station_cost_plan + invest_piles_cost_plan
        print(f"fitness_invest_plan:{fitness_invest_plan}")

        fitness = -fitness_invest_plan * PARA.INVEST_ALPHA - sum_travel_time * PARA.VALUE_OF_TIME * PARA.VALUE_OF_TRAVEL_TIME / 60 \
                  - sum_wait_time_1 * PARA.VALUE_OF_TIME * PARA.VALUE_OF_WAIT_TIME / 60

        return fitness

    def get_fitness_all_individual_parallel_offspring(self,offspring):
        parallel_start = time.perf_counter()
        try:
            index_list = [i for i in range(len(offspring))]
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                individual_fitness_list = list(
                    executor.map(fitness, [self] * len(offspring), offspring, index_list))
            return individual_fitness_list
        finally:
            self.parallel_simulation_seconds += time.perf_counter() - parallel_start
    def ind2vec(self, ind):
        """(y,n) → PSO"""
        y, n = ind
        return np.array(y + n, dtype=float)

        # =====================================================
        # Save Log
        # =====================================================

    def save_log(
            self,
            generation,
            generation_best,
            history_best,
            best_solution
    ):

        with open(self.log_file, 'a') as f:
            f.write(

                f"{generation},"

                f"{self.evaluation_count},"

                f"{generation_best},"

                f"{history_best},"

                f"\"{best_solution}\"\n"

            )

    def vec2ind(self, x_vec):
        """
        """
        x = np.clip(x_vec, 0, 1e9)
        y = np.round(x[:self.candidate_cs_num]).astype(int).tolist()
        n = np.round(x[self.candidate_cs_num:]).astype(int).tolist()

        ind = (y, n)
        ind = self.repair(ind)
        ind = self.repair_solution(ind)
        ind = self.repair(ind)
        return ind

    def optimize(self):
        start_time = time.time()
        best_ind = None
        best_fit = -10e6

        ind_lst = []
        for i in range(self.pop_size):
            ind = self.vec2ind(self.X[i])
            ind_lst.append(ind)
        print(ind_lst)
        fit_lst = self.get_fitness_all_individual_parallel_offspring(ind_lst)
        for (fit, index) in fit_lst:
            self.P_best_fit[index] = fit
            if fit > self.G_best_fit:
                self.G_best_fit = fit
                self.G_best = self.X[index].copy()

        for it in range(self.max_iter):
            iter_start = time.time()
            w = 0.9 - 0.5 * (it / self.max_iter)
            ind_eva_lst = []

            # Temporary storage for pre-update positions
            temp_X = self.X.copy()
            Q_experiences = []

            for i in range(self.pop_size):
                if np.random.rand() < self.lr_prob:
                    # Utilize Knowledge
                    d_i = self.klm.utilizeKnowledge(self.X[i])
                    self.X[i] = self.X[i] + 2 * np.random.rand() * d_i
                    self.X[i] = np.clip(self.X[i], self.lb, self.ub)
                else:
                    # Standard PSO update
                    r1, r2 = np.random.rand(2, self.dim)
                    self.V[i] = w * self.V[i] + 1.49618 * r1 * (self.P_best[i] - self.X[i]) + \
                                1.49618 * r2 * (self.G_best - self.X[i])
                    self.X[i] = np.clip(self.X[i] + self.V[i], self.lb, self.ub)

                ind = self.vec2ind(self.X[i])
                self.X[i] = self.ind2vec(ind)
                ind_eva_lst.append(ind)

            fit_result = self.get_fitness_all_individual_parallel_offspring(ind_eva_lst)

            generation_fitness = []
            for item in fit_result:
                if isinstance(item, tuple):
                    generation_fitness.append(item[0])
                else:
                    generation_fitness.append(item)

            for i in range(self.pop_size):
                fit = generation_fitness[i]
                if fit > self.P_best_fit[i]:
                    Q_experiences.append((temp_X[i], self.X[i] - temp_X[i]))
                    self.P_best_fit[i] = fit
                    self.P_best[i] = self.X[i].copy()

                if fit > self.G_best_fit:
                    self.G_best_fit = fit
                    self.G_best = self.X[i].copy()

            # Learning from Experiences to Update KLM
            self.klm.learningKnowledge(Q_experiences, epochs=10)

            self.archive.extend(ind_eva_lst)
            self.archive_fitness.extend(generation_fitness)
            self.evaluation_count += len(ind_eva_lst)

            generation_best = max(generation_fitness)
            best_fit = max(self.archive_fitness)
            best_idx = np.argmax(self.archive_fitness)
            best_ind = self.archive[best_idx]

            self.best_history.append(best_fit)
            self.generation_best_history.append(generation_best)

            # save log
            self.save_log(
                it,
                generation_best,
                best_fit,
                best_ind[1]
            )
            self.history.append(self.G_best_fit)
            print(
                f"Iter {it + 1:02d}/{self.max_iter} | Best Fit: {self.G_best_fit:.2f} | : {time.time() - iter_start:.1f}s")
            if self.evaluation_count >= self.max_evaluations:
                break

        print(f"\nLog saved to:\n{self.log_file}")
        print(f"\nKL-PSO ！: {time.time() - start_time:.1f}s")
        # best_ind_dec = self.vec2ind(best_ind)
        return




def parse_args():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--iterations', type=int, default=PARA.ITERATIONS_KLPSO)
    parser.add_argument('--population_size', type=int, default=PARA.POPULATION_SIZE_GA)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--candidate_cs_names', type=list, default=PARA.CANDIDATE_CS_NAMES)
    parser.add_argument('--selected_cs_names', type=list, default=[])
    parser.add_argument('--selected_cs_piles', type=list, default=[])
    parser.add_argument('--candidate_cs_num', type=int, default=PARA.DIM)
    parser.add_argument('--max_piles', type=int, default=PARA.MAX_PILES)
    parser.add_argument('--min_piles', type=int, default=PARA.MIN_PILES)
    parser.add_argument('--max_evaluations', type=int, default=1000)
    parser.add_argument('--max_build', type=int, default=PARA.MAX_BUILD)
    parser.add_argument('--max_workers', type=int, default=50)
    parser.add_argument('--elites_radio', type=float, default=PARA.ELITES_RADIO)
    parser.add_argument('--sim_day', type=int, default=PARA.SIM_DAY)
    parser.add_argument('--sim_time', type=int, default=PARA.SIM_TIME_END)
    parser.add_argument('--sim_length', type=int, default=PARA.SIM_LENGTH)
    parser.add_argument('--time_limit', type=int, default=PARA.RUN_TIME_LIMIT)
    parser.add_argument('--seed_num', type=int, default=1)
    parser.add_argument('--vehcount', type=int, default=3000)
    parser.add_argument('--early_stopping_patience', type=int, default=PARA.EARLY_STOPPING_PATIENCE)
    parser.add_argument('--d_path', type=str,
                        default=CASE_10nodes)
    parser.add_argument('--o_path', type=str, default="")
    parser.add_argument('--log', type=str, default="fcs,scs,ev,gen,bus")
    parser.add_argument('--btime', type=int, default=PARA.SIM_TIME_BEGIN)
    parser.add_argument('--randomize_pbuy', type=str2bool, default=PARA.RANDOMIZE_PBUY)
    parser.add_argument('--run_name', type=str, default="KLPSO_iteration_")


    return parser.parse_args()

class RunKLPSO:
    def __init__(self, seed, ev_count, max_evaluations, nodes):
        self.seed = seed
        self.ev_count = ev_count
        self.max_evaluations = max_evaluations
        self.nodes = nodes


    def run(self):
        algorithm_start = time.perf_counter()

        args = parse_args()
        args.max_evaluations = self.max_evaluations
        args.seed = self.seed
        args.vehcount = self.ev_count

        args.o_path = os.path.join(
            LOG_DIR_10,
            f"nodes_{self.nodes}_seed_{self.seed}_evcounts_{self.ev_count}",
            f"Baseline",
            f"KLPSO_seed_{self.seed}"
        )
        KLPSO = FitnessEVCL(args)
        KLPSO.optimize()

        total_seconds = time.perf_counter() - algorithm_start
        parallel_seconds = KLPSO.parallel_simulation_seconds
        other_seconds = total_seconds - parallel_seconds

        timing_dir = os.path.join(LOG_FIT_DIR_10,
            f"veh{self.ev_count}_max_eva{self.max_evaluations}",
            "Baseline", "algorithm_timing")
        os.makedirs(timing_dir, exist_ok=True)
        timing_file = os.path.join(timing_dir, "algorithm_timing_simple.csv")
        fields = [
            "Method",
            "Seed",
            "Parallel time (s)",
            "Other time (s)",
            "Total time (s)",
        ]

        row = {
            "Method": "KLPSO",
            "Seed": self.seed,
            "Parallel time (s)": f"{parallel_seconds:.6f}",
            "Other time (s)": f"{other_seconds:.6f}",
            "Total time (s)": f"{total_seconds:.6f}",
        }
        needs_header = not os.path.isfile(timing_file) or os.path.getsize(timing_file) == 0
        with open(timing_file, "a", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if needs_header:
                writer.writeheader()
            writer.writerow(row)

        print(f"[Timing] Summary CSV: {timing_file}", file=sys.__stdout__)
        print(
            f"[Timing] KLPSO | parallel={parallel_seconds:.3f}s | "
            f"other={other_seconds:.3f}s | total={total_seconds:.3f}s",
            file=sys.__stdout__,
        )
        return


if __name__ == '__main__':

   klpso = RunKLPSO(seed=1,ev_count=1000,max_evaluations=100,nodes=10)
   klpso.run()
