import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CASE_37nodes = os.path.join(
    BASE_DIR,
    "case_37nodes",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "sumo_37nodes"
)
CASE_10nodes = os.path.join(
    BASE_DIR,
    "sim_10nodes",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_37nodes"
)

CASE_10nodes_DEPART = os.path.join(
    BASE_DIR,
    "sim_saea_10nodes_depart",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_37nodes"
)


CASE_50nodes = os.path.join(
    BASE_DIR,
    "sim_saea_50nodes",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_Yancheng"
)

CASE_Panyu_50nodes = os.path.join(
    BASE_DIR,
    "sim_panyu",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_Panyu"
)

CASE_80nodes = os.path.join(
    BASE_DIR,
    "sim_saea_80nodes",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_Yancheng"
)

CASE_120nodes = os.path.join(
    BASE_DIR,
    "sim_saea_120nodes",
    "sim_main",
    "sim_algorithm_main",
    "cases",
    "std_Yancheng"
)



RESULT_DIR = os.path.join(BASE_DIR, "results")

LOG_DIR = os.path.join(BASE_DIR, "logs")

LOG_DIR_10 = os.path.join(BASE_DIR,"add_exp_10node", "data_logs")

LOG_DIR_50 = os.path.join(BASE_DIR,"add_exp_50node", "data_logs")

LOG_DIR_80 = os.path.join(BASE_DIR,"add_exp_80node", "data_logs")

LOG_DIR_Panyu_50 = os.path.join(BASE_DIR,"add_exp_Panyu_50node", "data_logs")

LOG_FIT_DIR_10 = os.path.join(BASE_DIR,"add_exp_10node", "result_logs")

LOG_FIT_DIR_50 = os.path.join(BASE_DIR,"add_exp_50node", "result_logs")

LOG_FIT_DIR_Panyu_50 = os.path.join(BASE_DIR,"add_exp_Panyu_50node", "result_logs")

LOG_FIT_DIR_80 = os.path.join(BASE_DIR,"add_exp_80node", "result_logs")

LOG_FIT_DIR_120 = os.path.join(BASE_DIR,"add_exp_output_error", "result_logs","120")

FCS_PATH_80nodes = os.path.join(CASE_80nodes,"candidate_80_Yancheng.xml")

FCS_PATH_50nodes = os.path.join(CASE_50nodes,"candidate_50_Yancheng.xml")

FCS_PATH_120nodes = os.path.join(CASE_120nodes,"candidate_120_Yancheng.xml")

FCS_PATH_Panyu_50nodes = os.path.join(CASE_Panyu_50nodes,"std_Panyu.fcs.xml")