# ============================================================
# 10-node EV charging station siting problem - parameter table
# ------------------------------------------------------------
# Solution encoding (DIM = 10, index 0..9 maps to CS1..CS10):
#   0 = do not build
#   1 = build, 15 piles  (PILE_RANK_SFGLO[1])
#   2 = build, 30 piles  (PILE_RANK_SFGLO[2])
#
# Two cost models coexist and serve different purposes:
#   (1) Constraint cost (used by initialization / feasibility check):
#       COST_3 per station + COST_4 per pile
#   (2) Objective cost (investment term of the fitness):
#       COST_STATION_DAY / COST_PILE_FCS_DAY in $/day
# ============================================================

# ------------------------------------------------------------
# 1. Problem size and budget constraint
# ------------------------------------------------------------
DIM = 10            # number of candidate sites (CS1..CS10)
MAX_BUILD = 10      # maximum number of stations that may be built
MIN_PILES = 5       # minimum piles per station (lower bound of local search)
MAX_PILES = 30      # maximum piles per station (= PILE_RANK_SFGLO[2])

COST_3 = 25         # constraint cost: fixed cost per station
COST_4 = 4          # constraint cost: cost per charging pile
BUDGET = 1450       # upper bound of the constraint cost; it equals the cost of
                    # building all 10 sites at full size, so the budget never
                    # becomes active with the current values

# ------------------------------------------------------------
# 2. Economic parameters (objective / fitness)
# ------------------------------------------------------------
INVEST_ALPHA = 0.1              # weight of the investment term
COST_STATION_DAY = 55           # amortized station cost, $/day
COST_PILE_FCS_DAY = 8.8         # amortized pile cost, $/day

VALUE_OF_TIME = 0.25            # base value of time, $/min
VALUE_OF_WAIT_TIME = 0.1        # weight of the waiting time
VALUE_OF_TRAVEL_TIME = 0.1      # weight of the detour time
# fitness = - INVEST_ALPHA * invest_cost
#           - sum_travel * VALUE_OF_TIME * VALUE_OF_TRAVEL_TIME / 60
#           - sum_wait   * VALUE_OF_TIME * VALUE_OF_WAIT_TIME   / 60

# ------------------------------------------------------------
# 3. Time and simulation
# ------------------------------------------------------------
SIM_TIME_BEGIN = 0      # simulation start (s)
SIM_TIME_END = 86400    # simulation end (s), i.e. one day
SIM_LENGTH = 900        # simulation step (s), i.e. 15 min
SIM_DAY = 1             # number of simulated days
RUN_TIME_LIMIT = 48     # wall-clock limit per run (h)
RANDOMIZE_PBUY = False  # whether the power purchase decision is randomized

# ------------------------------------------------------------
# 4. Encoding space
# ------------------------------------------------------------
CANDIDATE_CS_NAMES = ["CS1", "CS2", "CS3", "CS4", "CS5",
                      "CS6", "CS7", "CS8", "CS9", "CS10"]

PILE_RANK_SFGLO = [0, 15, 30]   # encoded value -> number of piles
PILE_RANK_ENCODE = [0, 1, 2]    # set of legal encoded values

variables = [
    {'name': f'x{i + 1}', 'type': 'integer', 'bounds': (0, 2)}
    for i in range(DIM)
]

# Site adjacency (used by local search / neighborhood mutation)
neighbor_dict = {
    0: [1, 2, 3],
    1: [0, 3],
    2: [0, 3, 4],
    3: [0, 2, 4],
    4: [3, 5, 6],
    5: [2, 3, 4, 9],
    6: [3, 4, 8],
    7: [6],
    8: [9],
    9: [5, 8],
}

# ------------------------------------------------------------
# 5. Main IMA loop
# ------------------------------------------------------------
MAX_ITER_OUTER = 100            # maximum number of outer iterations
ELITES_RADIO = 0.1              # fraction of elites kept in each generation
EARLY_STOPPING_PATIENCE = 1000  # generations without improvement before stopping

# ------------------------------------------------------------
# 6. SAEA (surrogate-assisted evolutionary algorithm)
# ------------------------------------------------------------
POPULATION_SIZE_SAEA = 50
GENERATIONS_SAEA = 10
INIT_SAMPLES_SAEA = 50
BATCH_SIZE = 50                 # number of real evaluations per generation
NUM_CANDIDATES_SAEA = 100       # number of candidates proposed per generation
LS_NUM_SAEA = 5                 # trigger local search after this many stagnant evaluations

ELITE_NUM_SFGLO = 5             # number of elite solutions forwarded to local search
MUTATE_RADIO_SFGLO = 0.1        # mutation probability
TOP_K_SFGLO = 5                 # number of elites entering the local search
STEP_MAX_MINUS = 5              # max piles removed in one local-search step
STEP_MAX_ADDS = 5               # max piles added in one local-search step
MAX_LS_EVA = 888                # evaluation budget of the local search

# ------------------------------------------------------------
# 7. Parallelism
# ------------------------------------------------------------
MAX_WORKERS = 25                # number of processes used for evaluation
