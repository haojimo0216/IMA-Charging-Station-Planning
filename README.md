# IMA: Informed Memetic Algorithm for Charging Station Planning under Expensive Traffic Simulation

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the official implementation of the **optimisation algorithms**
proposed in our paper — an **Informed Memetic Algorithm (IMA)** for the optimal placement
and sizing of electric-vehicle charging stations, plus four baseline methods (GA, PSO,
KLPSO, RCPS).

> ⚠️ **Algorithm-only release.** The traffic simulation engine that provides fitness
> evaluations is **not included** in this repository — it draws on the open-source V2Sim
> platform (Qian *et al.*, *IEEE TSG* 2025) and SUMO, and is not a contribution of this work.
> See [Attribution](#attribution) for the simulator papers, and the stub files under
> `sim_algorithm_main/` for the interface you must implement to run the algorithms.

If you find this code useful, please cite our paper:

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

---

## Method Overview

The problem is a **mixed-integer constrained optimisation**: choose a subset of *N* candidate sites
($y_{i} \in \{0,1\}$) and assign each open site a charger-count from a discrete ladder
($x_{i} \in \{0, \lfloor N_{\max}/2 \rfloor, N_{\max}\}$) to minimise a weighted social cost

```math
\min_{y,x} \ \alpha\,C_{\text{inv}}(y,x)
+ \beta\,\bar{W}(y,x)
+ \gamma\,\bar{T}(y,x)
\quad \text{s.t.} \quad
C_{\text{inv}} \le B
```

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
│   ├── Algorithm/                    # ★ All optimisation algorithms (OUR CONTRIBUTION)
│   │   ├── IMA.py                    #   Core proposed method (main entry point)
│   │   ├── GA.py                     #   Genetic Algorithm baseline
│   │   ├── PSO.py                    #   Particle Swarm Optimisation baseline
│   │   ├── KLPSO.py                  #   Knowledge-guided LPSO baseline
│   │   ├── RCPS.py                   #   Random Construction + Pattern Search
│   │   └── klm_fnn.py                #   KLM-FNN surrogate helper used by RCPS
│   │
│   └── sim_main/
│       └── sim_algorithm_main/
│           ├── sim_single.py         # ⚠️  Stub — implement work() yourself
│           ├── SAEA_FIT_NO_PARRELL.py # ⚠️  Stub — FitnessLS wrapper (sequential)
│           ├── SAEA_FIT_PARRELL.py   # ⚠️  Stub — FitnessEVCL wrapper (parallel)
│           └── cases/std_37nodes/    #   10-node test scenario (SUMO net + trips)
│
└── cases/                            # ★ Real-world case studies (proposed paper scenarios)
    ├── Yancheng/                     #   Yancheng, Jiangsu — 50 CS candidates
    └── Panyu/                        #   Panyu, Guangzhou — 50 CS candidates
```

### Where to start?

- **Read the paper first** — Section IV describes the three IMA components (ESA-GA, SKLS, KFM)
- **Understand the algorithms** → `sim_10nodes/Algorithm/IMA.py` (and GA.py / PSO.py / ...)
- **Plug in your simulator** → `sim_10nodes/sim_main/sim_algorithm_main/sim_single.py`
- **Change parameters / switch scenario** → `parameter_manager_10node.py` + `path_manager.py`

---

## Installation

### 1. Python dependencies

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

Core stack: `numpy scipy matplotlib pandas scikit-learn`. Optional helpers
(`tensorflow`, `xgboost`, etc.) are only needed for RCPS and plotting scripts.

### 2. Traffic simulator (**you must provide this**)

The optimisation algorithms call `sim_single.work()` to evaluate candidate solutions.
This repository ships a **stub only**. You must implement this function using your own
simulator — or use the V2Sim + SUMO combination described in the Attribution section.

**Interface to implement:**

```python
# sim_single.py — implement this function
def work(pars: dict) -> tuple[dict, float]:
    """
    Run one simulation evaluation and return:
        wait_time_dict : dict mapping EV_id -> waiting time (minutes)
        sum_travel_time : float, total travel / detour time (minutes)
    """
    raise NotImplementedError
```

If you use SUMO (recommended), install [SUMO ≥ 1.20](https://sumo.dlr.de/docs/Installing.html)
and ensure `sumo` / `sumo-gui` are on your `PATH`. The `traci`, `sumolib`, and `libsumo`
modules are shipped with SUMO itself.

### 3. Smoke test

```bash
# Verify algorithm imports work (no simulator needed)
python -c "from sim_10nodes.Algorithm.IMA import *; print('IMA OK')"
python -c "from sim_10nodes.sim_main.sim_algorithm_main.sim_single import work; print('Stub OK')"
```

---

## Quick Start

> ⚠️ **You must implement `sim_single.work()` first** — see Installation Section 2.
> The algorithms import successfully without a simulator, but fitness evaluation
> will raise `NotImplementedError` until you plug one in.

All algorithm scripts live under `sim_10nodes/Algorithm/`. They share the same CLI surface:

```bash
# Run IMA (proposed method)
python sim_10nodes/Algorithm/IMA.py

# Or run any baseline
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

```math
\text{fitness} = -\Big( w_{1} \cdot C_{\text{inv}} + w_{2} \cdot \bar{W} \cdot \varphi_{\text{time}} + w_{3} \cdot \bar{T} \cdot \varphi_{\text{time}} \Big)
```

| Constant | Value | Role |
|----------|-------|------|
| `INVEST_ALPHA` ($w_{1}$) | `0.1` | Investment-cost weight |
| `VALUE_OF_WAIT_TIME` ($w_{2}$) | `10` | Wait-time weight |
| `VALUE_OF_TRAVEL_TIME` ($w_{3}$) | `0.1` | Detour-time weight |
| `VALUE_OF_TIME` ($\varphi_{\text{time}}$) | `0.25` | Time-to-money rate (CNY / min) |

Changing any of these constants and re-running `IMA.py` is sufficient to reproduce the
**10-node quick-start** experiments. To reproduce the paper's main results (five Yancheng
instances with $N_{c} \in \{50, 80, 120\}$ and $|V| \in \{3000, 6000, 10000\}$), edit the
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

### What this repository contains

✅ **Original contributions of this work:**
- The **IMA algorithm** (ESA-GA + SKLS + KFM) — `sim_10nodes/Algorithm/IMA.py`
- Four **baseline algorithms** (GA, PSO, KLPSO, RCPS) — `sim_10nodes/Algorithm/*.py`
- **Hyperparameter configurations** — `parameter_manager_*.py`, `path_manager.py`
- **Real-world scenario data** — `cases/Yancheng/` and `cases/Panyu/`

❌ **NOT included (and not our contribution):**
- The traffic simulation engine — originally based on [**V2Sim**](https://github.com/fmy-xfk/v2sim)
  (Qian *et al.*, *IEEE Transactions on Smart Grid*, 2025,
  [DOI: 10.1109/TSG.2025.3560976](https://doi.org/10.1109/TSG.2025.3560976)), built on
  [SUMO](https://sumo.dlr.de/) + [TraCI](https://sumo.dlr.de/docs/TraCI.html). The full
  simulator source (traffic dispatch, queuing model, plugin system, statistics engine,
  probability tables) has been removed from this repository — only interface stubs remain.

### Papers to cite

If you use this code, please cite **both** our paper and the simulator papers:

1. **Our algorithm paper** (main citation):
   > Jin, Q., *et al*. "Informed Memetic Algorithm for Charging Station Planning under
   > Expensive Traffic Simulation." *IEEE Transactions on Intelligent Transportation Systems*, 2025.

2. **V2Sim / traffic modeling** (for the simulator engine):
   > Qian, X., *et al*. "V2Sim: An Open-Source Simulator for EV Charging Station Planning
   > and Operation." *IEEE Transactions on Smart Grid*, vol. 16, no. 1, pp. 437–447, 2025.

3. **EV charging-demand and battery-depletion models** (used within the simulator):
   > Abibou, M., *et al*. "Real-time EV charging management for parking lots." (2026)
   > Bedogni, L., *et al*. "An electric vehicle charging scenario simulator." (2015)
   > Liu, H., *et al*. "EV charging demand modeling under uncertainty." (2024)
