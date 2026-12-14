# IMA: Informed Memetic Algorithm for Charging Station Planning under Expensive Traffic Simulation

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![SUMO](https://img.shields.io/badge/SUMO-1.20+-brightgreen.svg)](https://sumo.dlr.de/)
[![License](https://img.shields.io/badge/license-Apache_2.0-blue.svg)](LICENSE)

This repository contains the official implementation of an **Informed Memetic Algorithm (IMA)**
for the optimal placement and sizing of electric-vehicle charging stations. The framework wraps a
**surrogate-assisted evolutionary algorithm** with **information-guided local search** and operates
over an expensive **traffic microsimulation** (built on SUMO) — where a single fitness evaluation
can take minutes to hours.

If you find this code useful, please cite our paper (placeholder):

> Jin, Q., *et al*. "Informed Memetic Algorithm for Charging Station Planning under Expensive
> Traffic Simulation." *IEEE Transactions on Intelligent Transportation Systems*, 2025.

---

## Table of Contents

- [Method Overview](#method-overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Baselines](#baselines)
- [License](#license)

---

## Method Overview

The problem is a **mixed-integer constrained optimisation**: choose a subset of *N* candidate sites
($y_i \in \{0,1\}$) and assign each open site a charger-count from a discrete ladder
($x_i \in \{0, \lfloor N_{\max}/2 \rfloor, N_{\max}\}$) to minimise a weighted social cost

$$
\min_{y,x} \quad \alpha\,C_{\text{inv}}(y,x)
+ \beta\,\bar{W}(y,x)
+ \gamma\,\bar{T}(y,x)
\quad \text{s.t.} \quad
C_{\text{inv}} \le B
$$

where $\bar{W}$ and $\bar{T}$ are the mean EV waiting and detour times returned by the traffic
simulator, and $B$ is a construction budget.

**IMA** integrates three synergistic components into a closed-loop memetic framework:

| Component | Role | What it does |
|-----------|------|--------------|
| **ESA-GA** (Ensemble Surrogate-Assisted GA) | Global exploration | A genetic algorithm whose fitness evaluations are replaced by an ensemble surrogate (Gaussian process + random forest), drastically reducing reliance on expensive simulations. Only a small fraction of candidates are evaluated by the real simulator and appended to a growing database that periodically retrains the surrogate. |
| **SKLS** (Simulation Knowledge-guided Local Search) | Local refinement | Starting from the Top-$K$ elite solutions returned by ESA-GA, SKLS perturbs charger counts at **key stations identified from simulation-derived knowledge** — high waiting time, low utilisation, or neighbouring stations — to push solutions toward higher quality. |
| **KFM** (Knowledge Feedback Mechanism) | Cross-stage information transfer | Extracts reusable search knowledge from the SKLS-refined elite solutions and generates a new initial population for the next ESA-GA iteration. This closes the loop: simulation knowledge $\rightarrow$ local improvement $\rightarrow$ global evolution, enabling continuous reuse of limited evaluation budget. |

The three components run in an **alternating loop**: ESA-GA explores → SKLS refines the elites → KFM feeds knowledge back → next ESA-GA iteration, until the evaluation budget $E$ is exhausted. See Section IV of the paper for the full derivation and pseudo-code.

---

## Repository Structure

```
IMA_10node/
├── README.md
├── requirements.txt                  # Python dependencies
├── parameter_manager_10node.py       # All tunable hyperparameters (PARA.*)
├── path_manager.py                   # Absolute / relative path constants
│
├── sim_10nodes/
│   ├── Algorithm/                    # ★ All optimisation algorithms live here
│   │   ├── IMA.py                    #   Core proposed method (main entry point)
│   │   ├── GA.py                     #   Genetic Algorithm baseline
│   │   ├── PSO.py                    #   Particle Swarm Optimisation baseline
│   │   ├── KLPSO.py                  #   Knowledge-guided LPSO baseline
│   │   ├── RCPS.py                   #   Random Construction + Pattern Search
│   │   ├── klm_fnn.py                #   KLM-FNN surrogate helper used by RCPS
│   │   └── Weight_Sensitivity_Analysis/   # Auxiliary scripts
│   │
│   └── sim_main/
│       └── sim_algorithm_main/
│           ├── sim/                  # ★ Core simulator package (import sim.*)
│           │   ├── traffic/          #   Vehicle dispatch, station routing
│           │   ├── statistics/        #   Output parsing (wait-time, detour)
│           │   ├── plugins/          #   Observer plugins (OCUR, PDN, OCUR, v2g)
│           │   └── sim_core.py        #   24-hour traffic generator
│           ├── sim_single.py         #   ⭐ One-shot simulation entrypoint
│           ├── cases/std_37nodes/     #   10-node test scenario (SUMO net + trips)
│           ├── fgui/                 #   Optional PyQt GUI
│           └── requirements.txt      #   sim_algorithm_main own deps
│
├── cases/                            # ★ Real-world case studies (proposed paper scenarios)
│   ├── Yancheng/                     #   Yancheng, Jiangsu — 50 FCS candidates
│   │   ├── osm.net.xml.gz            #   SUMO network (OSM-derived, gzipped)
│   │   ├── candidate_50_Yancheng.xml #   Candidate site set
│   │   ├── std_Yancheng.fcs.xml      #   Fixed charging stations (existing infrastructure)
│   │   ├── std_Yancheng.scs.xml      #   Slow charging stations
│   │   ├── std_Yancheng.veh.xml.gz   #   24-h traffic demand (gzipped)
│   │   ├── osm.sumocfg               #   SUMO configuration
│   │   ├── plugins.plg.xml           #   Plugin manager config
│   │   └── ...                       #   Additional cfg / netccfg / polycfg files
│   │
│   └── Panyu/                        #   Panyu, Guangzhou — 50 FCS candidates
│       ├── osm.net.xml.gz            #   SUMO network (OSM-derived, gzipped)
│       ├── Panyu_FCS_candidates_50.csv  #   Candidate site coordinates
│       ├── map.osm                   #   Raw OSM extract (geographic names in zh)
│       ├── std_Panyu.fcs.xml         #   Fixed charging stations
│       ├── std_Panyu.scs.xml         #   Slow charging stations
│       ├── std_Panyu.veh.xml.gz      #   24-h traffic demand (gzipped)
│       ├── osm.sumocfg               #   SUMO configuration
│       ├── plugins.plg.xml           #   Plugin manager config
│       └── ...                       #   Additional cfg / netccfg / polycfg files
│
└── sim_saea_10nodes_congestion/      # Alternative scenario: peak-hour congestion plugin
```

### Where to start?

- **Run the proposed method** → `python sim_10nodes/Algorithm/IMA.py`
- **Run a baseline** → `python sim_10nodes/Algorithm/GA.py` (or `PSO.py`, `KLPSO.py`, `RCPS.py`)
- **Understand the simulator** → `sim_10nodes/sim_main/sim_algorithm_main/sim_single.py`
- **Change parameters / switch scenario** → `parameter_manager_*.py` (one file per scenario) + `path_manager.py`

---

## Installation

### 1. SUMO traffic simulator (required)

Download and install [SUMO ≥ 1.20](https://sumo.dlr.de/docs/Installing.html). IMA relies on SUMO
for vehicle routing, queuing, and detour-time measurement. After installation, make sure
`%SUMO_HOME%` (or `$SUMO_HOME` on Linux) points to the SUMO root directory and that `sumo` and
`sumo-gui` are on your `PATH`.

The `traci`, `sumolib`, and `libsumo` Python modules are **shipped with SUMO itself** — they are
not installable from PyPI. They are imported automatically once SUMO is on your `PATH`.

### 2. Python dependencies

```bash
# Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# Install project dependencies
pip install -r requirements.txt
```

The hard scientific stack is `numpy scipy matplotlib pandas scikit-learn`. Optional visualisation
and deep-learning helpers (`pyecharts`, `tensorflow`, `xgboost`, etc.) are only needed for the
baselines and plotting scripts listed in the paper's appendix.

### 3. Smoke test

```bash
python -c "from sim_10nodes.sim_main.sim_algorithm_main.sim_single import work; print('OK')"
python -c "import traci, sumolib; print('SUMO OK')"
```

Both commands should print their expected output with no errors.

---

## Quick Start

All algorithm scripts live under `sim_10nodes/Algorithm/`. They share the same CLI surface:

```bash
# Run IMA (default configuration, wall-clock budget specified per scenario)
python sim_10nodes/Algorithm/IMA.py

# Or run any baseline with the same interface
python sim_10nodes/Algorithm/GA.py
python sim_10nodes/Algorithm/PSO.py
python sim_10nodes/Algorithm/KLPSO.py
python sim_10nodes/Algorithm/RCPS.py
```

### Common CLI flags (all scripts)

| Flag | Default | Meaning |
|------|---------|---------|
| `--seed` / `-s` | `1` | Random seed (GA seed) |
| `--vehcount` | `3000` | Number of EVs to simulate |
| `--seed_num` | `1` | Repeats per configuration (Monte Carlo) |
| `--max_workers` | `25` | Parallel simulator workers (respect your RAM) |
| `--run_name` | timestamp | Prefix for output log files |
| `--o_path` | `logs/` | Directory for result CSVs |

Example — reproduce the 5-seed statistical tests from the paper:

```bash
python sim_10nodes/Algorithm/IMA.py --seed 1 --vehcount 3000 --seed_num 5 --max_workers 10
```

### Outputs

Each run writes to `logs/<run_name>/`:

- `fitness_history.csv` — surrogate-assisted cost trajectory
- `best_solution.csv` — best $(y, x)$ found (open sites + chargers per site)
- `sim_summary_*.json` — per-real-evaluation wait time, detour time, investment cost
- Individual `sim_runs/<individual_id>/` folders with raw SUMO output

---

## Configuration

All tunable constants live in one file per scenario. **This repository ships with the 10-site
synthetic network** — a small, fast scenario intended for quick local testing. The full-size
Yancheng experiments reported in the paper require switching to `parameter_manager_50node.py`,
`parameter_manager_80node.py`, or `parameter_manager_120node.py` and replacing the case folder
under `sim_10nodes/sim_main/sim_algorithm_main/cases/` (see `path_manager.py`).

### 10-node quick-start scenario (`parameter_manager_10node.py`)

The values below match the code exactly. Use them to verify the pipeline before launching a
full Yancheng run.

### Simulation scenario

| Constant | Value | Meaning |
|----------|-------|---------|
| `SIM_TIME_BEGIN` / `SIM_TIME_END` | `0` / `86400` | 24-hour horizon (seconds) |
| `VEH_COUNT` | `3000` | Total EV fleet |
| `SIM_DAY` | `1` | Calendar day to run |
| `RUN_TIME_LIMIT` | `48` | Wall-clock budget (hours) |

### Optimisation hyperparameters

| Constant | Value | Meaning |
|----------|-------|---------|
| `MAX_PILES` / `MIN_PILES` | `30` / `5` | Charger-count ladder bounds |
| `BUDGET` | `1450` | Construction budget (CNY-equivalent) |
| `POPULATION_SIZE_SAEA` / `GENERATIONS_SAEA` | `50` / `10` | EA-population / generation count |
| `NUM_CANDIDATES_SAEA` | `100` | Candidates evaluated per surrogate generation |
| `TOP_K_SFGLO` | `5` | Top-K forwarded to local search |
| `STEP_MAX_MINUS` / `STEP_MAX_ADDS` | `5` | Max chargers removed / added per KFM step |

### Cost weights (fitness composition)

The GA / EA fitness is:

$$
\text{fitness} = -\Big( w_1 \cdot C_{\text{inv}} + w_2 \cdot \bar{W} \cdot \varphi_{\text{time}} + w_3 \cdot \bar{T} \cdot \varphi_{\text{time}} \Big)
$$

| Constant | Value | Role |
|----------|-------|------|
| `INVEST_ALPHA` ($w_1$) | `0.1` | Investment-cost weight |
| `VALUE_OF_WAIT_TIME` ($w_2$) | `10` | Wait-time weight |
| `VALUE_OF_TRAVEL_TIME` ($w_3$) | `0.1` | Detour-time weight |
| `VALUE_OF_TIME` ($\varphi_{\text{time}}$) | `0.25` | Time-to-money rate (CNY / min) |

Changing any of these constants and re-running `IMA.py` is sufficient to reproduce the
**10-node quick-start** experiments. To reproduce the paper's main results (five Yancheng
instances with $N_c \in \{50, 80, 120\}$ and $|V| \in \{3000, 6000, 10000\}$), edit the
corresponding `parameter_manager_*.py` file and update `path_manager.py` to point to the
correct SUMO case directory.

---

## Baselines

All five methods below use **the same scenario, budget, and simulator** — only the search
mechanism differs, making the comparison strictly fair.

| File | Method | Key Mechanism |
|------|--------|---------------|
| `IMA.py` | **IMA (proposed)** | ESA-GA + SKLS + KFM informed local search |
| `GA.py` | Genetic Algorithm | Blind crossover + mutation (no surrogate, no local search) |
| `PSO.py` | Particle Swarm | Inertia-weighted velocity update |
| `KLPSO.py` | Knowledge-guided LPSO | PSO + heuristic charger rebalancing |
| `RCPS.py` | Random Construction + Pattern Search | KLM-FNN surrogate + coordinate-descent |

---

## Attribution

The traffic--charging simulation component draws on the open-source
[**V2Sim**](https://github.com/fmy-xfk/v2sim) platform (Qian *et al.*, *IEEE TSG* 2025,
[DOI:10.1109/TSG.2025.3560976](https://doi.org/10.1109/TSG.2025.3560976)) built on
[SUMO](https://sumo.dlr.de/) + [TraCI](https://sumo.dlr.de/docs/TraCI.html), and on the
battery-depletion and EV charging-demand models from Abibou *et al.* (2026), Bedogni *et al.*
(2015), and Liu *et al.* (2024). Our optimisation algorithms (IMA + baselines) are original
contributions of this work.

If you use this code, please cite both our paper and the modelling papers above.

***

## License

**Algorithm layer** (`sim_10nodes/Algorithm/`): Apache License 2.0.

**Simulation layer** (`sim_10nodes/sim_main/sim_algorithm_main/`): BSD 3-Clause — see the
[LICENSE](file:///d:/金卿瑞/项目1_IMA/Informed_Memetic_Algorithm_for_Charging_Station_Planning_under_Expensive_Traffic_Simulation/IMA_10node/sim_10nodes/sim_main/sim_algorithm_main/LICENSE)
in that folder.
