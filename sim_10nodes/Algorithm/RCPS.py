"""
=========================================================
Pure Relation-based SAEA
RM-DE-SAEA
(Relation-Model-based Differential Evolution
 Surrogate-Assisted Evolutionary Algorithm)
=========================================================

Features
--------
1. Pure Relation-based SAEA
2. Differential Evolution
3. Relation surrogate model
4. XGBoost relation classifier
5. Expensive simulation evaluation
6. Archive-based optimization
7. Relation-based candidate selection

=========================================================
"""
import argparse
import csv
import time
import os
import random
import sys
import datetime

import numpy as np
from xgboost import XGBClassifier
from concurrent.futures import ProcessPoolExecutor
import  IMA_10node. sim_10nodes. sim_main. sim_algorithm_main. sim_single as sim_single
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
# ========================================================= # PROJECT ROOT # =========================================================
BASE_DIR1 = os.path.dirname( os.path.dirname( os.path.abspath(__file__) ) )
if BASE_DIR1 not in sys.path:
    sys.path.append(BASE_DIR1)

SIM_DIR = os.path.join(
    BASE_DIR1,
    "sim_main",
    "sim_algorithm_main"
)



# =========================================================
# Example Expensive Simulation
# Replace this by your V2Sim evaluation
# =========================================================

# ---------- Fitness function ----------
def fitness(args, individual, ind_index):
    y, n = individual
    plan_csname = [name for name, d in zip(args.candidate_cs_names, y) if d == 1]
    plan_cspiles = [num for num in n if num != 0]
    selected_name_list = [args.candidate_cs_names[i - 1] for i in args.selected_cs_names]
    plan_name_list = [x for x in plan_csname if x not in selected_name_list]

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
        info = opath, u, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list
        fit = args.get_one_fitness(info)
        fitness_list_1.append(fit)
    fitness = float(np.average(fitness_list_1))
    # cost = args.compute_cost(n)
    # if cost > BUDGET:
    #     fitness = fitness - args.penalty_func(cost)

    sys.stdout = sys.__stdout__
    print(f"fitness:{fitness}")
    return (fitness, ind_index)



# =========================================================
# Relation-based SAEA
# =========================================================

class RM_DE_SAEA:

    def __init__(self, args_input):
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


        self.average_path_cost = 1
        self.iteration = 0
        self.ind_index = 0
        self.ranked_population = None
        self.fitness_dict = {}
        # Main-process parallel batch wall time, including the initial evaluation.
        # Keep a plain float to preserve Windows ProcessPoolExecutor pickling.
        self.parallel_simulation_seconds = 0.0

        # =====================================
        # population
        # =====================================
        self.population = self.initial_population()
        print(self.population)

        # =====================================
        # archive
        # =====================================

        self.archive = []

        self.archive_fitness = []

        # =====================================
        # initial expensive evaluations
        # =====================================

        print("Initial expensive evaluations...")
        fitness = self.get_fitness_all_individual_parallel()
        fitness_lst = []
        for f in fitness:
            fitness_lst.append(f[0])

        self.archive.extend(self.population)

        self.archive_fitness.extend(fitness_lst)

        self.evaluation_count = len(self.population)

        # =====================================
        # relation model
        # =====================================

        self.relation_model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.9,
            eval_metric='logloss'
        )

        self.best_history = []

        # =====================================
        # log system
        # =====================================

        self.generation_best_history = []

        self.result_path = os.path.join(
            LOG_FIT_DIR_10,
            f"veh{self.vehcount}_max_eva{self.max_evaluations}",
            "Baseline",
            "RCPS",
            f"RCPS_veh{self.vehcount}_max_eva{self.max_evaluations}_seed{self.seed}"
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
            f"RCPS_seed{self.seed}_{timestamp}.csv"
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

    # =====================================================
    # Initialization
    # =====================================================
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
        max_station = self.candidate_cs_num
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
        opath, seed, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list = info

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

        fitness = -fitness_invest_plan * PARA.INVEST_ALPHA - sum_travel_time * PARA.VALUE_OF_TIME * PARA.VALUE_OF_TRAVEL_TIME / 60 \
                  - sum_wait_time_1 * PARA.VALUE_OF_TIME * PARA.VALUE_OF_WAIT_TIME / 60


        return fitness

    def get_fitness_all_individual_parallel(self):
        # Initial population: wall time of the complete parallel evaluation.
        # Never wrap/reassign fitness() or instance methods passed to workers.
        parallel_start = time.perf_counter()
        try:
            index_list = [i for i in range(self.population_size)]
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                individual_fitness_list = list(
                    executor.map(fitness, [self] * self.population_size, self.population, index_list))
            return individual_fitness_list
        finally:
            self.parallel_simulation_seconds += time.perf_counter() - parallel_start

    def get_fitness_all_individual_parallel_offspring(self,offspring):
        # Selected offspring: same measurement as initial population.
        parallel_start = time.perf_counter()
        try:
            index_list = [i for i in range(len(offspring))]
            with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
                individual_fitness_list = list(
                    executor.map(fitness, [self] * len(offspring), offspring, index_list))
            return individual_fitness_list
        finally:
            self.parallel_simulation_seconds += time.perf_counter() - parallel_start

    # =====================================================
    # Flatten encoding
    # =====================================================

    def flatten_individual(self, individual):

        y, n = individual

        return np.array(y + n)



    # =====================================================
    # Relation Dataset
    # =====================================================

    def build_relation_dataset(self):

        rx = []

        ry = []

        N = len(self.archive)

        for i in range(N):

            for j in range(i + 1, N):

                xi = self.flatten_individual(
                    self.archive[i]
                )

                xj = self.flatten_individual(
                    self.archive[j]
                )

                yi = self.archive_fitness[i]

                yj = self.archive_fitness[j]

                # maximization problem
                label = 1 if yi > yj else 0

                rx.append(
                    np.concatenate([xi, xj])
                )

                ry.append(label)

                rx.append(
                    np.concatenate([xj, xi])
                )

                ry.append(1 - label)

        return np.array(rx), np.array(ry)

    # =====================================================
    # Train relation model
    # =====================================================

    def train_relation_model(self):

        rx, ry = self.build_relation_dataset()

        self.relation_model.fit(rx, ry)

    # =====================================================
    # Relation scoring
    # =====================================================
    def relation_score(self, candidate):

        cand = self.flatten_individual(
            candidate
        )

        score = 0

        for x in self.archive:

            x_flat = self.flatten_individual(x)

            feature = np.concatenate(
                [cand, x_flat]
            ).reshape(1, -1)

            pred = self.relation_model.predict(
                feature
            )[0]

            if pred == 1:
                score += 1
            elif pred == 0:
                score -= 1
            feature_rev = np.concatenate(
                [x_flat, cand]
            ).reshape(1, -1)

            pred_rev = self.relation_model.predict(
                feature_rev
            )[0]
            
            if pred_rev == 0:
                score += 1
            elif pred_rev == 1:
                score -= 1
        return score
    # =====================================================
    # DE Mutation
    # =====================================================

    def de_mutation(self, target_idx):

        idxs = [
            idx for idx in range(self.population_size)
            if idx != target_idx
        ]

        a_idx, b_idx, c_idx = random.sample(
            idxs,
            3
        )

        a = self.population[a_idx]
        b = self.population[b_idx]
        c = self.population[c_idx]

        ya, na = a
        yb, nb = b
        yc, nc = c

        # =====================================
        # binary mutation
        # =====================================

        mutant_y = []

        for i in range(self.candidate_cs_num):

            prob = random.random()

            if prob < 0.5:

                mutant_y.append(ya[i])

            else:

                mutant_y.append(
                    1 if (
                            yb[i] - yc[i]
                    ) > 0 else 0
                )

        # =====================================
        # integer mutation
        # =====================================

        mutant_n = []

        for i in range(self.candidate_cs_num):

            val = int(

                round(

                    na[i]
                    + PARA.F * (
                            nb[i] - nc[i]
                    )

                )

            )

            val = max(
                0,
                min(val, self.max_piles)
            )

            mutant_n.append(val)

        return mutant_y, mutant_n

    # =====================================================
    # DE Crossover
    # =====================================================

    def de_crossover(self, target, mutant):

        ty, tn = target

        my, mn = mutant

        child_y = []

        child_n = []

        for i in range(self.candidate_cs_num):

            if random.random() < PARA.CR:

                child_y.append(my[i])

                child_n.append(mn[i])

            else:

                child_y.append(ty[i])

                child_n.append(tn[i])

        child = (child_y, child_n)

        child = self.repair(child)

        return child

    # =====================================================
    # Generate offspring
    # =====================================================

    def generate_offspring(self):

        offspring = []

        for i in range(self.population_size):

            target = self.population[i]

            mutant = self.de_mutation(i)

            child = self.de_crossover(
                target,
                mutant
            )

            offspring.append(child)

        return offspring

    # =====================================================
    # Environmental Selection
    # =====================================================

    def environmental_selection(self):

        idx = np.argsort(
            self.archive_fitness
        )[::-1]

        idx = idx[:self.population_size]

        self.population = [
            self.archive[i]
            for i in idx
        ]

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

    # =====================================================
    # Main Loop
    # =====================================================

    def run(self):
        generation = 0
        best_fit = max(
          self.archive_fitness
        )

        best_idx = np.argmax(
          self.archive_fitness
        )

        best_ind = self.archive[
          best_idx
        ]
        self.save_log(
            generation,
            best_fit,
            best_fit,
            best_ind
        )

        while (

                self.evaluation_count
                < self.max_evaluations

        ):

            generation += 1

            print(
                f"\n==============================="
            )

            print(
                f"Generation {generation}"
            )

            print(
                f"==============================="
            )

            # =================================
            # train relation model
            # =================================

            print(
                "Training relation model..."
            )

            self.train_relation_model()

            # =================================
            # generate offspring
            # =================================

            offspring = self.generate_offspring()

            # =================================
            # relation-based scoring
            # =================================

            print(
                "Relation-based selection..."
            )

            scores = [

                self.relation_score(ind)

                for ind in offspring

            ]

            top_idx = np.argsort(scores)[
                      -PARA.REAL_EVAL_PER_GEN:
                      ]

            selected = [

                offspring[i]

                for i in top_idx

            ]

            # =================================
            # real expensive evaluations
            # =================================

            print(
                f"Real expensive evaluations:"
                f" {PARA.REAL_EVAL_PER_GEN}"
            )

            fit_result = self.get_fitness_all_individual_parallel_offspring(selected)

            # =================================
            # only extract fitness value
            # =================================

            generation_fitness = []

            for item in fit_result:

                if isinstance(item, tuple):

                    generation_fitness.append(item[0])

                else:

                    generation_fitness.append(item)

            # =================================
            # archive update
            # =================================

            self.archive.extend(selected)

            self.archive_fitness.extend(generation_fitness)


            self.evaluation_count += (
                PARA.REAL_EVAL_PER_GEN
            )


            # =================================
            # environmental selection
            # =================================

            self.environmental_selection()

            # =================================
            # best solution
            # =================================

            generation_best = max(
                generation_fitness
            )

            best_fit = max(
                self.archive_fitness
            )

            best_idx = np.argmax(
                self.archive_fitness
            )

            best_ind = self.archive[
                best_idx
            ]

            self.best_history.append(
                best_fit
            )

            self.generation_best_history.append(
                generation_best
            )

            # =================================
            # save log
            # =================================

            self.save_log(
                generation,
                generation_best,
                best_fit,
                best_ind[1]
            )

            print(
                f"Evaluation Count = "
                f"{self.evaluation_count}"
            )

            print(
                f"Best Fitness = "
                f"{best_fit:.4f}"
            )

            print(
                f"Best Individual = "
                f"{best_ind}"
            )
            print(f"\nLog saved to:\n{self.log_file}")
        return

def parse_args():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--iterations', type=int, default=PARA.ITERATION_RSAEA)
    parser.add_argument('--population_size', type=int, default=PARA.POPULATION_SIZE_RSAEA)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--candidate_cs_names', type=list,
                        default=PARA.CANDIDATE_CS_NAMES)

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
    parser.add_argument('--run_name', type=str, default="RCPS_iteration_")
    return parser.parse_args()

class RunRCPS:
    def __init__(self, seed, ev_count, max_evaluations, nodes):
        self.seed = seed
        self.ev_count = ev_count
        self.max_evaluations = max_evaluations
        self.nodes = nodes

    def run(self):
        # Start before object initialization: it includes expensive initial evaluations.
        algorithm_start = time.perf_counter()
        args = parse_args()
        args.max_evaluations = self.max_evaluations
        args.seed = self.seed
        args.vehcount = self.ev_count

        args.o_path = os.path.join(
            LOG_DIR_10,
            f"nodes_{self.nodes}_evcounts_{self.ev_count}_max_eva_{self.max_evaluations}",
            f"Baseline",
            f"RCPS_seed_{self.seed}"
        )
        r_saea = RM_DE_SAEA(args)
        r_saea.run()

        # Exactly the same CSV format and destination as GA, KLPSO and PSO.
        total_seconds = time.perf_counter() - algorithm_start
        parallel_seconds = r_saea.parallel_simulation_seconds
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
            "Method": "RCPS",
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
            f"[Timing] RCPS | parallel={parallel_seconds:.3f}s | "
            f"other={other_seconds:.3f}s | total={total_seconds:.3f}s",
            file=sys.__stdout__,
        )
        return


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()

    rcps = RunRCPS(seed=1, ev_count=1000, max_evaluations=100, nodes=10)
    rcps.run()

