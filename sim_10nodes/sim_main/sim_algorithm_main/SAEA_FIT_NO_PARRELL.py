import numpy as np
import random
import sys

import IMA_10node.sim_10nodes.sim_main.sim_algorithm_main.sim_single as sim_single

import parameter_manager_10node as para

VALUE_OF_WAIT_TIME = para.VALUE_OF_WAIT_TIME  # $/min
VALUE_OF_TRAVEL_TIME = para.VALUE_OF_TRAVEL_TIME  # $/min

VALUE_OF_TIME = para.VALUE_OF_TIME  # $/min
INVEST_ALPHA = para.INVEST_ALPHA  # Weight of investment cost in fitness
COST_STATION_DAY = para.COST_STATION_DAY  # Daily station construction cost $/day
COST_PILE_FCS_DAY = para.COST_PILE_FCS_DAY  # Daily pile construction cost $/day



class FitnessLS:
    def __init__(self, args_input):
        self.min_piles = args_input.min_piles
        self.max_piles = args_input.max_piles
        self.vehcount = args_input.vehcount
        self.randomize_pbuy = args_input.randomize_pbuy

        self.candidate_cs_num = args_input.candidate_cs_num  # Number of candidate charging stations
        self.candidate_cs_names = args_input.candidate_cs_names  # Names of candidate charging stations
        self.selected_cs_names = args_input.selected_cs_names  # Names of existing charging stations
        self.selected_cs_piles = args_input.selected_cs_piles
        self.plan_cs_num = self.candidate_cs_num - len(self.selected_cs_names)
        self.max_build = args_input.max_build  # Max number of stations to build
        self.min_stations = args_input.min_stations  # Min number of stations to build

        self.population = []
        self.population_size = len(self.population)

        self.seed = args_input.seed
        self.index_ind = 0
        self.max_workers = args_input.max_workers
        self.seed_num = args_input.seed_num
        self.sim_day = args_input.sim_day
        self.sim_time = args_input.sim_time
        # self.sim_time = 20000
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
        self.fitness_file = f"{self.o_path}\\{self.run_name}{self.iteration}\\fitness.txt"

    # ---------- Decode ----------
    def decode_individual_no_rank(self, ind):
        n = [j for j in ind]
        y = [0 if i == 0 else 1 for i in n]
        return self.repair((y, n))

    def decode_individual(self, ind):
        n = [self.cs_piles_rank[j] for j in ind]
        return n

    # ---------- Constraint repair ----------
    def repair(self, individual):
        y, n = individual
        # Limit to at most MAX_BUILD stations

        if sum(y) > self.max_build:
            ones = [i for i, v in enumerate(y) if v == 1]
            for j in random.sample(ones, sum(y) - self.max_build):
                y[j], n[j] = 0, 0
        # Ensure y=0 => n=0
        for i in range(self.candidate_cs_num):
            if y[i] == 0:
                n[i] = 0
            else:
                n[i] = max(self.min_piles, min(n[i], self.max_piles))
        for i, name in enumerate(self.selected_cs_names):
            if y[name - 1] == 0 or n[name - 1] != self.selected_cs_piles[i]:
                y[name - 1] = 1
                n[name - 1] = self.selected_cs_piles[i]

        if sum(y) ==0 or sum(n) ==0:
            random_index = random.randint(0, len(y) - 1)
            y[random_index] = 1
            n[random_index] = 1

        return (y, n)


    def find_sublist_index_2d(self,sub, two_d_list):
        """
        Find the row index of a sublist in a 2D list where it appears as a complete row
        :param sub: 1D sublist to search for
        :param two_d_list: 2D list to search in
        :return: Matching row index (int); -1 if not found
        """
        for idx, row in enumerate(two_d_list):
            if row == sub:
                return idx
        return -1

    # ---------- Build FCS command from encoding ----------
    def build_fcs_cmd(self, cspiles, csname, randomize_pbuy):
        slots_str = ",".join(map(str, cspiles))
        names_str = ",".join(csname)
        return f"-slots_list {slots_str} -cs-names {names_str} -seed {self.seed} -randomize-pbuy {randomize_pbuy}"

    # ---------- Build vehicle and trip command ----------
    def build_veh_cmd(self, seed):
        return f"-n {self.vehcount} -day {self.sim_day} -seed {seed} -v 0 -mode auto"

    # ---------- Check if this solution has been evaluated before ----------
    def check_dict(self, fit_dict, individual):
        if fit_dict.get(f"{individual}") is None:
            return False
        else:
            return True

    # ---------- Fitness function ----------
    def fitness(self, individual):
        # individual = (y, n)
        # time = args.sim_day * 24 * 60 * 60
        # time = 20000
        # Fitness runs simulation with FCS commands generated from individual, computing day-level cost
        y, n = individual
        # All CS names and pile counts
        plan_csname = [name for name, d in zip(self.candidate_cs_names, y) if d == 1]
        plan_cspiles = [num for num in n if num != 0]

        selected_name_list = [self.candidate_cs_names[i - 1] for i in self.selected_cs_names]
        plan_name_list = [x for x in plan_csname if x not in selected_name_list]

        randomize_pbuy = self.randomize_pbuy
        cmd_str = self.build_fcs_cmd(plan_cspiles, plan_csname, randomize_pbuy)

        seed = [self.seed + i for i in range(self.seed_num)]
        opath = f"{self.o_path}\\{self.run_name}{self.iteration}"
        loglist = ""
        fitness_list_1 = []
        use_radio_list = []
        wait_time_list = []
        travel_time = 0
        # Run command
        for u in seed:
            cmd_veh = self.build_veh_cmd(u)
            print(cmd_str)
            print(cmd_veh)
            info = opath, u, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list
            fit,wait_time_lst,use_radio,travel_time = self.get_one_fitness(info)
            fitness_list_1.append(fit)
            use_radio_list.append(use_radio)
            wait_time_list.append(wait_time_lst)
        fitness = float(np.average(fitness_list_1))
        avg_use_radio_list = np.mean(np.array(use_radio_list), axis=0)  # axis=0 -> mean along vertical axis
        avg_wait_time_list = np.mean(np.array(wait_time_list), axis=0)
        return fitness,avg_wait_time_list,avg_use_radio_list,travel_time

    def get_one_fitness(self, info):
        opath, seed, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list = info

        # new_path = os.path.join(opath, f"seed{seed}")
        dict_run = {"d": self.d_path, "b": self.btime, "l": self.sim_length, "o": opath, "seed": seed,
                    "log": loglist,
                    "e": self.sim_time,
                    "gen-fcs": cmd_str, "gen-veh": cmd_veh}
        wait_time_dict,sum_travel_time = sim_single.work(dict_run)
        csname = wait_time_dict.keys()
        # Create empty dict to store results
        index_result = {}
        wait_time_lst = []
        use_radio_lst = []
        sum_wait_time_1 = 0
        # Iterate over each element in target list
        for element in csname:
            # Find all indices of current element in reference list
            # indices = [idx for idx, val in enumerate(plan_csname) if val == element]
            sys.stdout = sys.__stdout__
            # print(f"{element}| wait time:{wait_time_dict[element][0]} min")
            sum_wait_time_1 += wait_time_dict[element][0]
            wait_time_lst.append(wait_time_dict[element][0])
            use_radio_lst.append(wait_time_dict[element][1])
        sys.stdout = sys.__stdout__
        print(f"piles_sum_wait_time：{sum_wait_time_1}")


        fitness_op_all = 0
        fitness_op_plan = 0
        # Fitness counts only newly added CS costs (existing ones excluded)
        # all_csname = fitness_dict.keys()
        #
        # for name in all_csname:
        #     fitness_op_all += fitness_dict[name]

        # for name in plan_name_list:
        #     fitness_op_plan += fitness_dict[name]
        invest_station_cost_plan = COST_STATION_DAY * (len(plan_csname)) * self.sim_day
        invest_piles_cost_plan = COST_PILE_FCS_DAY * sum(plan_cspiles) * self.sim_day
        fitness_invest_plan = invest_station_cost_plan + invest_piles_cost_plan

        fitness = -fitness_invest_plan * INVEST_ALPHA - sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60 \
                  - sum_wait_time_1 * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60
        sys.stdout = sys.__stdout__
        # with open(self.fitness_file, 'a') as f:
        #     f.write(f"fitness = -fitness_invest_plan * INVEST_ALPHA - sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60 - sum_wait_time * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60\n"
        #       f"fitness = -{fitness_invest_plan} * {INVEST_ALPHA} - {sum_travel_time} * {VALUE_OF_TIME} * {VALUE_OF_TRAVEL_TIME} / 60 - {sum_wait_time_1} * {VALUE_OF_TIME} *{VALUE_OF_WAIT_TIME} / 60\n"
        #       f"fitness = -{fitness_invest_plan * INVEST_ALPHA} - {sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60} - {sum_wait_time_1 * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60}\n "
        #       f"fitness = {fitness}")
        #     f.write(f"\n")

        return fitness,wait_time_lst,use_radio_lst,sum_travel_time


    def black_box_function(self, individual):
        individual_decode = self.decode_individual_no_rank(individual)
        fit_avg, wait_list, use_list, travel_time = self.fitness(individual_decode)
        self.iteration += 1
        return fit_avg, wait_list, use_list, travel_time

    def black_box_function_two_level_encode(self, individual):
        fit_avg, wait_list, use_list, travel_time = self.fitness(individual)
        self.iteration += 1
        return fit_avg, wait_list, use_list, travel_time
