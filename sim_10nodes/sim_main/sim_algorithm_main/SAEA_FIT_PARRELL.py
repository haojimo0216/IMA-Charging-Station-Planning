import math
import multiprocessing
import os
import sys
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import random
from concurrent.futures import ProcessPoolExecutor

import sim_saea_10nodes_depart.sim_main.sim_algorithm_main.sim_single as sim_single

import parameter_manager_10node as para

VALUE_OF_WAIT_TIME = para.VALUE_OF_WAIT_TIME  # $/min
VALUE_OF_TRAVEL_TIME = para.VALUE_OF_TRAVEL_TIME  # $/min
VALUE_OF_TIME = para.VALUE_OF_TIME  # $/min
INVEST_ALPHA = para.INVEST_ALPHA  # 在适应度中投资成本的重要程度
COST_STATION_DAY = para.COST_STATION_DAY #日化建站成本 $/天
COST_PILE_FCS_DAY = para.COST_PILE_FCS_DAY #日化建桩成本 $/天

# ---------- 适应度函数 ----------
def fitness(args, individual, ind_index):
    # individual = (y, n)
    # time = args.sim_day * 24 * 60 * 60
    # time = 20000
    # 这里适应度函数应该是 individual 产生FCS的命令 生成对应的FCS文件 在仿真环境中运行 仅仅计算了day天的成本
    y, n = individual
    # 所有cs的名称和
    plan_csname = [name for name, d in zip(args.candidate_cs_names, y) if d == 1]
    plan_cspiles = [num for num in n if num != 0]

    selected_name_list = [args.candidate_cs_names[i - 1] for i in args.selected_cs_names]
    plan_name_list = [x for x in plan_csname if x not in selected_name_list]

    randomize_pbuy = args.randomize_pbuy
    cmd_str = args.build_fcs_cmd(plan_cspiles, plan_csname, randomize_pbuy)

    seed = [args.seed + i for i in range(args.seed_num)]
    folder = f"{args.run_name}{args.iteration}"
    fname = f"individual_{ind_index}"
    opath = os.path.join(args.o_path, folder, fname)
    loglist = ""
    fitness_list_1 = []
    # 运行命令
    for u in seed:
        cmd_veh = args.build_veh_cmd(u)
        print(cmd_str)
        print(cmd_veh)
        info = opath, u, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list
        fitness_list_1.append(args.get_one_fitness(info))

    fitness = float(np.average(fitness_list_1))
    # args.fitness_file = f"{args.o_path}\\{args.run_name}{args.iteration}\\fitness.txt"
    #
    # with open(args.fitness_file, 'a') as f:
    #     f.write(f"Individual {args.ind_index}: {individual}\n")
    #     # f.write(f"plan cs names : {plan_name_list}\n")
    #     # f.write(f"plan cs piles : {n}\n")
    #     # f.write(f"plan cs op fitness:\n")
    #     # for name in plan_name_list:
    #     #     f.write(f"   {name}--> {fitness_dict[name]}\n")
    #     # f.write(f"plan cs op fitness: {fitness_op_plan}\n")
    #     # f.write(f"plan cs invest fitness: {fitness_invest_plan}\n")
    #     # f.write(f"plan cs total fitness: {fitness_cost_plan}\n")
    #     # f.write("=======================================\n")
    #     # f.write(f"selected cs names : {selected_name_list}\n")
    #     # f.write(f"selected cs piles : {args.selected_cs_piles}\n")
    #     # f.write(f"selected cs op fitness:\n")
    #     # for name in selected_name_list:
    #     #     f.write(f"   {name}--> {fitness_dict[name]}\n")
    #     # f.write(f"all cs op fitness: {fitness_op_all}\n")
    #
    #     f.write(f"plan cs invest fitness: {-fitness_invest_plan}\n")
    #     f.write(f"sum travel time : {-sum_travel_time}\n")
    #     f.write(f"sum wait time : {-sum_wait_time}\n")
    #     f.write(
    #         f"fitness = -{fitness_invest_plan}*{INVEST_ALPHA} - {sum_travel_time}*{VALUE_OF_TIME} * {VALUE_OF_TRAVEL_TIME} /60 - {sum_wait_time}*{VALUE_OF_TIME}*{VALUE_OF_WAIT_TIME}  /60  \n"
    #         f"        = -{fitness_invest_plan * INVEST_ALPHA} - {sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60} - {sum_wait_time * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60}\n "
    #         f"        = {fitness}\n")
    #     f.write("=======================================\n")
    #     # f.write(f"all cs invest fitness: {fitness_invest_all}\n")
    #     # f.write(f"all cs total fitness: {fitness_cost_all}\n")
    #     f.write("\n")
    #     f.write("\n")

    return (fitness, ind_index)


class FitnessEVCL:
    def __init__(self, args_input):
        self.population_1 = []
        self.min_piles = args_input.min_piles
        self.max_piles = args_input.max_piles
        self.vehcount = args_input.vehcount
        self.randomize_pbuy = args_input.randomize_pbuy

        self.candidate_cs_num = args_input.candidate_cs_num  # 候选站的数目
        self.candidate_cs_names = args_input.candidate_cs_names  # 候选站的名称
        self.selected_cs_names = args_input.selected_cs_names  # 已有充电站的名称
        self.selected_cs_piles = args_input.selected_cs_piles
        self.plan_cs_num = self.candidate_cs_num - len(self.selected_cs_names)
        self.max_build = args_input.max_build  # 最大建站数目
        self.min_stations = args_input.min_stations  # 最小建站数目

        self.population_size = len(self.population_1)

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
        folder_name = f"{self.run_name}{self.iteration}"
        self.fitness_file = os.path.join(self.o_path, folder_name, "fitness.txt")

    # ---------- 解码 ----------
    def decode_individual(self, ind):
        # 确保 ind 中的所有元素都是 int 类型
        ind = [int(j) for j in ind]
        print(ind)
        n = [self.cs_piles_rank[j] for j in ind]
        y = [0 if i == 0 else 1 for i in n]

        return self.repair((y, n))
    # ---------- 约束修复 ----------
    def repair(self, individual):
        y, n = individual
        # 限制最多建 MAX_BUILD 个站

        if sum(y) > self.max_build:
            ones = [i for i, v in enumerate(y) if v == 1]
            for j in random.sample(ones, sum(y) - self.max_build):
                y[j], n[j] = 0, 0
        # 确保 y=0 => n=0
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
        查找子列表在二维列表中作为完整行的索引
        :param sub: 待查找的一维子列表
        :param two_d_list: 二维列表
        :return: 匹配的行索引（int）；若无匹配返回 -1
        """
        for idx, row in enumerate(two_d_list):
            if row == sub:
                return idx
        return -1
        # ---------- 依据编码生成快充站的cmd ----------
    def build_fcs_cmd(self, cspiles, csname, randomize_pbuy):
        slots_str = ",".join(map(str, cspiles))
        names_str = ",".join(csname)

        return f"-slots_list {slots_str} -cs-names {names_str} -seed {self.seed} -randomize-pbuy {randomize_pbuy}"

    # ---------- 生成汽车和trip的cmd ----------
    def build_veh_cmd(self, seed):
        return f"-n {self.vehcount} -day {self.sim_day} -seed {seed} -v 0 -mode auto"

    # ---------- 检查是否求过该解 ----------
    def check_dict(self, fit_dict, individual):
        if fit_dict.get(f"{individual}") is None:
            return False
        else:
            return True

    def get_one_fitness(self, info):
        opath, seed, loglist, cmd_str, cmd_veh, plan_csname, plan_cspiles, selected_name_list, plan_name_list = info

        # new_path = os.path.join(opath, f"seed{seed}")
        dict_run = {"d": self.d_path, "b": self.btime, "l": self.sim_length, "o": opath, "seed": seed,
                    "log": loglist,
                    "e": self.sim_time,
                    "gen-fcs": cmd_str, "gen-veh": cmd_veh}

        wait_time_dict, sum_travel_time = sim_single.work(dict_run)

        csname = wait_time_dict.keys()
        # 创建空字典存储结果
        index_result = {}
        sum_wait_time_1 = 0

        # 遍历目标列表中的每个元素
        for element in csname:
            # 查找当前元素在基准列表中的所有索引
            # indices = [idx for idx, val in enumerate(plan_csname) if val == element]
            sys.stdout = sys.__stdout__
            # print(f"{element}| wait time:{wait_time_dict[element][0]} min")
            sum_wait_time_1 += wait_time_dict[element][0]
        sys.stdout = sys.__stdout__

        invest_station_cost_plan = COST_STATION_DAY * (len(plan_csname)) * self.sim_day
        invest_piles_cost_plan = COST_PILE_FCS_DAY * sum(plan_cspiles) * self.sim_day
        fitness_invest_plan = invest_station_cost_plan + invest_piles_cost_plan

        fitness = -fitness_invest_plan * INVEST_ALPHA - sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60 \
                  - sum_wait_time_1 * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60
        sys.stdout = sys.__stdout__
        print(f"fitness = -fitness_invest_plan * INVEST_ALPHA - sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60 - sum_wait_time * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60\n"
              f"fitness = -{fitness_invest_plan} * {INVEST_ALPHA} - {sum_travel_time} * {VALUE_OF_TIME} * {VALUE_OF_TRAVEL_TIME} / 60 - {sum_wait_time_1} * {VALUE_OF_TIME} *{VALUE_OF_WAIT_TIME} / 60\n"
              f"fitness = -{fitness_invest_plan * INVEST_ALPHA} - {sum_travel_time * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60} -{sum_wait_time_1 * VALUE_OF_TIME * VALUE_OF_WAIT_TIME / 60}\n "
              f"fitness = {fitness}")


        return fitness

        # ---------- 并行计算适应度值 ----------
    def get_fitness_all_individual_parallel(self):
        import os
        os.environ['OPENBLAS_NUM_THREADS'] = '1'
        os.environ['MKL_NUM_THREADS'] = '1'
        # Prepare arguments for each individual
        # args_process = [individual for index, individual in enumerate(self.population)]
        index_list = [i for i in range(len(self.population_1))]
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            individual_fitness_list = list(
                executor.map(fitness, [self] * self.population_size, self.population_1, index_list))
        return individual_fitness_list

    def black_box_function(self, list_individual, fidelity=0):
        self.iteration += 1
        print(f"list_individual:{list_individual}")
        list_individual_decode = []
        for index,ind in enumerate(list_individual):
            (y, n) = self.decode_individual(ind)
            list_individual_decode.append((y, n))
        self.population_1 = list_individual_decode
        self.population_size = len(list_individual_decode)
        fitness_list = self.get_fitness_all_individual_parallel()

        return fitness_list

    def black_box_function_noLS(self, list_individual, fidelity=0):
        self.iteration += 1
        list_individual_decode = []
        for index,ind in enumerate(list_individual):
            (y, n) = ind
            list_individual_decode.append((y, n))
        self.population_1 = list_individual_decode
        self.population_size = len(list_individual_decode)
        fitness_list = self.get_fitness_all_individual_parallel()

        return fitness_list


