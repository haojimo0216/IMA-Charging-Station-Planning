MAX_PILES = 30
MIN_PILES = 5
MAX_BUILD = 10

BUDGET = 1450  # Max possible = 2250 (all 10 sites at MAX_PILES=30)
COST_3 = 25  # Land / site cost per station
COST_4 = 4   # Charger pile cost

INVEST_ALPHA = 0.1  # Weight of investment cost in fitness
VALUE_OF_TIME = 0.25  # $/min
VALUE_OF_WAIT_TIME = 10  # $/min
VALUE_OF_TRAVEL_TIME = 0.01  # $/min

CANDIDATE_CS_NAMES = ["CS1", "CS2", "CS3", "CS4", "CS5", "CS6", "CS7", "CS8", "CS9", "CS10"]

COST_STATION_DAY = 55   # Amortized station construction cost, $/day
COST_PILE_FCS_DAY = 8.8 # Amortized charger pile construction cost, $/day

# SIM_TIME_BEGIN = 68400
# SIM_TIME_END = 79200
RUN_TIME_LIMIT = 48 # h
# SIM_TIME_BEGIN_SA = 68400
# SIM_TIME_END_SA = 79200
SIM_TIME_BEGIN = 0
SIM_TIME_END = 86400


MUTATION_RATE_GA = 0.10

PILE_RANK = [0,15,30]
PILE_RANK_ENCODE = [0,1,2]

DIM = 10
POPULATION_SIZE_GA = 50
ITERATION_GA = 60
SIM_LENGTH = 900
MUTATION_RATE = 0.1
SIM_DAY = 1
EARLY_STOPPING_PATIENCE = 1000
RANDOMIZE_PBUY = False

ELITES_RADIO = 0.1

# RSAEA
REAL_EVAL_PER_GEN = 50
F = 0.5
CR = 0.9
ITERATION_RSAEA = 60
POPULATION_SIZE_RSAEA = 50

# SF-GLO
PILE_RANK_SFGLO = [0,15,30]
LAMBDA_HAMMING_SFGLO = 0.1  # Weight of Hamming-distance penalty in SFGLO

MAX_TOP_NEXT_SFGLO = 10
ELITE_RADIO_SFGLO = 0.6
ELITE_NUM_SFGLO = 5
MUTATE_RADIO_SFGLO = 0.1

ITERATIONS_GA = 60

LAMBDA_HAMMING = 0.1  # Weight of Hamming-distance penalty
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
    9: [5, 8]
}

variables = [
    {'name': 'x1', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x2', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x3', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x4', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x5', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x6', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x7', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x8', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x9', 'type': 'integer', 'bounds': (0, 2)},
    {'name': 'x10', 'type': 'integer', 'bounds': (0, 2)}
]

MAX_ITRA_OUTER = 10
POPULATION_SIZE_SAEA = 5
GENERATIONS_SAEA = 5
INIT_SAMPLES_SAEA = 5
BATCH_SIZE = 5          # Number of real evaluations per generation
EARLY_STOPPING_PATIENCE_SAEA = 10
NUM_CANDIDATES_SAEA = 100
LS_NUM_SAEA = 5          # Trigger local search after this many unchanged evaluations
TOP_K_SFGLO = 5          # Number of elite solutions forwarded to local search

STEP_MAX_MINUS = 5
STEP_MAX_ADDS = 5


# KLPSO
POPULATION_SIZE_KLPSO = 5
ITERATIONS_KLPSO = 10

POPULATION_SIZE_noLS = 5
GENERATIONS_noLS = 10

MAX_LS_EVA = 888
MAX_WORKERS = 25