import argparse
import csv
import datetime
import os
import time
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



# def get_fitness_all_individual_parallel(args, max_workers):
#     # Prepare arguments for each individual
#     args_process = [[individual, index] for index, individual in enumerate(args.population)]
#     with ProcessPoolExecutor(max_workers=max_workers) as executor:
#         individual_fitness_list = list(executor.map(fitness, args, args_process))
#     return individual_fitness_list


class FitnessEVCL:
    def __init__(self, args_input):
        self.max_evaluations = args_input.max_evaluations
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

        self.population = self.initial_population()
        print(self.population)
        self.average_path_cost = 1
        self.iteration = 0
        self.ind_index = 0
        self.evaluation_count = 0
        # Main-process wall-clock counters; plain numeric attributes are safe
        # to pickle when ProcessPoolExecutor sends this object to workers.
        self.parallel_evaluation_count = 0
        self.parallel_simulation_seconds = 0.0
        self.ranked_population = None
        self.fitness_dict = {}

        # =====================================
        # log system
        # =====================================

        self.result_path = os.path.join(
            LOG_FIT_DIR_10,
            f"veh{self.vehcount}_max_eva{self.max_evaluations}",
            "Baseline",
            "GA",
            f"GA_seed{self.seed}"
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
            f"GA_seed{self.seed}_{timestamp}.csv"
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



    def repair_solution(self,individual):
        """
        Repair individual to strictly satisfy cost < budget (hard constraint).

        :param individual: Encoded tuple  (y, n)
        :param budget:     Upper cost bound (e.g. PARA.BUDGET)
        :param calc_cost:  Cost function callable
        """
        bin_part,num_part = individual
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
        csname = wait_time_dict.keys()
        index_result = {}
        sum_wait_time_1 = 0

        for element in csname:
            # indices = [idx for idx, val in enumerate(plan_csname) if val == element]
            sys.stdout = sys.__stdout__
            # element_name = "fcs_"+element
            # print(f"plan_csname:{plan_csname}")
            # print(f"element_name:{element_name}")
            indices = [idx for idx, val in enumerate(plan_csname) if val == element]
            # print(f"indices:{indices}")
            print(f"{element} | piles:{plan_cspiles[indices[0]]} | wait time:{wait_time_dict[element]} min")
            sum_wait_time_1 += wait_time_dict[element][0]
        sys.stdout = sys.__stdout__

        invest_station_cost_plan = PARA.COST_STATION_DAY * (len(plan_csname)) * self.sim_day
        invest_piles_cost_plan = PARA.COST_PILE_FCS_DAY * sum(plan_cspiles) * self.sim_day
        fitness_invest_plan = invest_station_cost_plan + invest_piles_cost_plan

        fitness = -fitness_invest_plan * PARA.INVEST_ALPHA - sum_travel_time * PARA.VALUE_OF_TIME * PARA.VALUE_OF_TRAVEL_TIME / 60 \
                  - sum_wait_time_1 * PARA.VALUE_OF_TIME * PARA.VALUE_OF_WAIT_TIME / 60

        return fitness
    def get_fitness_all_individual_parallel(self):
        # Prepare arguments for each individual
        # args_process = [individual for index, individual in enumerate(self.population)]
        index_list = [i for i in range(self.population_size)]
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            individual_fitness_list = list(executor.map(fitness, [self]*self.population_size, self.population, index_list))
        return individual_fitness_list

    def crossover(self, p1, p2):
        y1, n1 = p1
        y2, n2 = p2
        child_y = [y1[i] if random.random() < 0.5 else y2[i] for i in range(self.candidate_cs_num)]
        alpha = random.random()
        child_n = [int(round(alpha * n1[i] + (1 - alpha) * n2[i])) for i in range(self.candidate_cs_num)]
        (child_y, child_n) = self.repair((child_y, child_n))
        return self.repair(self.repair_solution((child_y, child_n)))

    def rank_population(self):
        # Only time the parent-side wait for this parallel evaluation batch.
        # Do NOT wrap/replace fitness() or bound methods passed to subprocesses.
        parallel_start = time.perf_counter()
        fitness = self.get_fitness_all_individual_parallel()
        self.parallel_simulation_seconds += time.perf_counter() - parallel_start
        batch_evaluations = len(fitness)
        self.parallel_evaluation_count += batch_evaluations
        self.evaluation_count += batch_evaluations
        fitness_list = []
        for i in range(self.population_size):
            fitness_list.append((self.population[i], fitness[i]))
        # fitness = [(chromosome, self.fitness(chromosome, index)) for (index, chromosome) in enumerate(self.population)]
        self.ranked_population = sorted(fitness_list, key=lambda f: f[1], reverse=True)

    def selection(self):
        selections = [self.ranked_population[i][0] for i in range(self.elites_num)]
        print(self.ranked_population)
        if self.roulette_selection:
            fitness = np.array([f for _, f in self.ranked_population], dtype=float)
            cum_prob = np.cumsum(fitness) / np.sum(fitness)
            for _ in range(self.population_size - self.elites_num):
                r = random.random()
                idx = np.searchsorted(cum_prob, r)
                selections.append(self.ranked_population[idx][0])
        else:
            for _ in range(0, self.population_size - self.elites_num):
                pick = random.randint(0, self.population_size - 1)
                selections.append(self.ranked_population[pick][0])
        self.population = selections

    def generate_population(self):
        length = self.population_size - self.elites_num
        children = self.population[:self.elites_num]
        for i in range(length):
            if random.random() < 0.7:
                elites_num = self.elites_num
                if self.elites_num == 1:
                    elites_num = self.elites_num + 1
                parent2 = self.population[random.randint(0, elites_num - 1)]
            else:
                parent2 = self.population[random.randint(self.elites_num, len(self.population) - 1)]
            parent1 = self.population[i]
            child = self.crossover(parent1, parent2)
            child_1 = self.repair(child)
            child_2 = self.repair(self.repair_solution(child_1))
            children.append(child_2)
        return children

    def mutate(self, individual):
        y, n = individual
        for i in range(self.candidate_cs_num):
            if random.random() < PARA.MUTATION_RATE_GA:
                y[i] = 1 - y[i]
            if random.random() < PARA.MUTATION_RATE_GA and y[i] == 1:
                n[i] = random.randint(self.min_piles, self.max_piles)
        (y, n) = self.repair((y, n))
        return self.repair(self.repair_solution((y, n)))

    def next_generation(self):
        self.rank_population()
        self.selection()
        self.population = self.generate_population()
        self.population[self.elites_num:] = [self.mutate(chromosome)
                                             for chromosome in self.population[self.elites_num:]]

    def prt_output(self):
        fitness = np.array([f for _, f in self.ranked_population], dtype=float)
        avg_fitness = np.mean(fitness)
        best_fitness = fitness[0]
        best_chromosome = self.ranked_population[0][0]
        return avg_fitness, best_fitness, best_chromosome

    def run(self):
        global start_time_laurent, time_limit, best_chromosome
        time_limit = self.time_limit * 3600
        start_time_laurent = time.time()
        self.fitness_file_total = os.path.join(self.o_path, f'fitness.txt')
        best_ind_his = []
        best_fit_his = -10e6
        for ind in range(0, self.iterations):
            self.iteration = ind + 1
            log_dir = os.path.join(self.o_path, f"{self.run_name}{self.iteration}")
            self.fitness_file = os.path.join(log_dir, f'fitness_iteration{self.iteration}.txt')
            os.makedirs(os.path.dirname(self.fitness_file), exist_ok=True)
            # self.seed = self.seed + self.iteration * 10

            gen_start_time = time.time()
            elapsed_time = time.time() - start_time_laurent
            if elapsed_time > time_limit:
                print(f"Time limit of {time_limit / 3600} hours reached. Stopping training.")
                break
            self.next_generation()
            self.ind_index = 0
            avg_fitness, best_fitness_gen, best_chromosome_gen = self.prt_output()
            if best_fitness_gen[0] > best_fit_his:
                best_ind_his = best_chromosome_gen
                best_fit_his = best_fitness_gen[0]

            cost = self.compute_cost(best_ind_his[1])
            # =====================================================
            # Save Log
            # =====================================================
            self.save_log(
                ind,
                best_fitness_gen[0],
                best_fit_his,
                best_ind_his[1]
            )
            with open(self.fitness_file_total, 'a') as f:
                f.write(
                    f"Iteration {ind + 1} | Evaluations {(ind + 1) * self.population_size} |Best individual: {best_ind_his} | Cost:{cost} | best fitness: {best_fit_his:.6f} | Time: {time.time() - gen_start_time} s\n")
            if self.evaluation_count >= self.max_evaluations:
                with open(self.fitness_file_total, 'a') as f:
                    f.write(
                        f"Maximum fitness evaluation {self.max_evaluations} limit reached.")
                break

        return best_ind_his[1], best_fit_his



def parse_args():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--iterations', type=int, default=PARA.ITERATION_GA)
    parser.add_argument('--population_size', type=int, default=PARA.POPULATION_SIZE_GA)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--candidate_cs_names', type=list, default=PARA.CANDIDATE_CS_NAMES)
    parser.add_argument('--selected_cs_names', type=list, default=[])
    parser.add_argument('--selected_cs_piles', type=list, default=[])
    parser.add_argument('--candidate_cs_num', type=int, default=PARA.DIM)
    parser.add_argument('--max_piles', type=int, default=PARA.MAX_PILES)
    parser.add_argument('--min_piles', type=int, default=PARA.MIN_PILES)
    parser.add_argument('--max_build', type=int, default=PARA.MAX_BUILD)
    parser.add_argument('--max_evaluations', type=int, default=1000)
    parser.add_argument('--max_workers', type=int, default=50)
    parser.add_argument('--elites_radio', type=float, default=PARA.ELITES_RADIO)
    parser.add_argument('--sim_day', type=int, default=PARA.SIM_DAY)
    parser.add_argument('--sim_time', type=int, default=PARA.SIM_TIME_END)
    parser.add_argument('--sim_length', type=int, default=PARA.SIM_LENGTH)
    parser.add_argument('--time_limit', type=int, default=PARA.RUN_TIME_LIMIT)
    parser.add_argument('--seed_num', type=int, default=1)
    parser.add_argument('--vehcount', type=int, default=3000)
    parser.add_argument('--early_stopping_patience', type=int, default=PARA.EARLY_STOPPING_PATIENCE)
    parser.add_argument('--d_path', type=str, default=CASE_10nodes)
    parser.add_argument('--o_path', type=str, default="")
    parser.add_argument('--log', type=str, default="fcs,scs,ev,gen,bus")
    parser.add_argument('--btime', type=int, default=PARA.SIM_TIME_BEGIN)
    parser.add_argument('--randomize_pbuy', type=str2bool, default=PARA.RANDOMIZE_PBUY)
    parser.add_argument('--run_name', type=str, default="GA_iteration_")


    return parser.parse_args()



class RunGA:
    def __init__(self, seed, ev_count, max_evaluations, nodes):
        self.seed = seed
        self.ev_count = ev_count
        self.max_evaluations = max_evaluations
        self.nodes = nodes

    def run(self):
        # Include argument parsing and initial population construction in total.
        algorithm_start = time.perf_counter()

        args = parse_args()
        args.max_evaluations = self.max_evaluations
        args.seed = self.seed
        args.vehcount = self.ev_count

        args.o_path = os.path.join(
            LOG_DIR_10,
            f"nodes_{self.nodes}_evcounts_{self.ev_count}_max_eva_{self.max_evaluations}",
            f"Baseline",
            f"GA_seed_{self.seed}"
        )
        genetic_algorithm = FitnessEVCL(args)
        best_ind, best_fit = genetic_algorithm.run()

        # Only three time metrics: parallel, other overhead, total.
        # The clock starts before initialization and ends after the GA run.
        total_seconds = time.perf_counter() - algorithm_start
        parallel_seconds = genetic_algorithm.parallel_simulation_seconds
        other_seconds = total_seconds - parallel_seconds

        # Write one new row per successful GA run.
        # Use a new filename to avoid mixing with the earlier detailed CSV schema.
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
            "Method": "GA",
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
            f"[Timing] GA | parallel={parallel_seconds:.3f}s | "
            f"other={other_seconds:.3f}s | total={total_seconds:.3f}s",
            file=sys.__stdout__
        )
        return best_ind, best_fit


if __name__ == '__main__':

   ga = RunGA(seed=1,ev_count=3000,max_evaluations=3000,nodes=10)
   best_ind, best_fit = ga.run()


