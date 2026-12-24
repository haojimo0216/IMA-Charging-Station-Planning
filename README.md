# IMA: Informed Memetic Algorithm for EV Charging-Station Planning

Official implementation of **IMA**, a simulation-in-the-loop memetic algorithm for the optimal
placement and sizing of electric-vehicle (EV) charging stations, evaluated on a coupled
traffic–power network with a microscopic traffic simulator.

Given 10 candidate sites, IMA decides which sites to build and how many piles to install
(0 / 15 / 30 per site) so as to minimise a weighted social cost — investment + EV detour time +
EV waiting time — subject to a construction budget.

---

## Method

IMA alternates three components until the evaluation budget is exhausted:

| Component | Role | What it does |
|-----------|------|--------------|
| **ESA-GA** | Global search | GA whose fitness is predicted by an ensemble surrogate (GP + RF + MLP); only a small batch is evaluated by the real simulator each generation, and the surrogate is retrained on the growing database. |
| **SKLS** | Local refinement | Simulation-knowledge-guided local search on the top-k elites: adjusts pile counts at key stations (long waiting time, low utilisation, or neighbours). |
| **KFM** | Feedback | Extracts knowledge from the refined elites and regenerates the initial population of the next ESA-GA round, closing the loop. |

```
ESA-GA (explore) → SKLS (refine elites) → KFM (feedback) → ESA-GA → ... → budget exhausted
```

---

## Repository structure

```
.
├── requirements.txt                # Python dependencies
├── parameter_manager_10node.py     # all tunable parameters (budget, pile ladder, weights)
├── path_manager.py                 # dataset and log paths
└── sim_10nodes/
    ├── Algorithm/
    │   └── IMA.py                  # main implementation (IMA / ESA-GA / SKLS / KFM)
    └── sim_main/sim_algorithm_main/
        ├── sim_single.py           # a single simulation run
        ├── SAEA_FIT_PARRELL.py     # parallel evaluation wrapper
        ├── SAEA_FIT_NO_PARRELL.py  # serial evaluation wrapper
        └── cases/std_37nodes/      # 37-node network, 10 candidate sites
```

The problem instance (`cases/std_37nodes/`) contains the SUMO network, the 10 candidate sites
(`37nodes.fcs.xml`), the slow-charging stations, the grid model and one day of EV demand.

---

## Installation

* Python >= 3.9
* [SUMO](https://sumo.dlr.de/docs/Installing.html) (provides `traci`, `sumolib`, `libsumo`)

```bash
pip install -r requirements.txt
```

---

## Quick start

Run from the project root so that `parameter_manager_10node` and `path_manager` are importable:

```bash
python -m sim_10nodes.Algorithm.IMA
```

The entry point is at the bottom of `sim_10nodes/Algorithm/IMA.py`:

```python
run_SFGLO = RunSFGLO(seed=1, ev_count=3000, max_evaluations=2000, nodes=10)
best_ind, best_f = run_SFGLO.run()
```

Logs (per-generation fitness, best solution, timing breakdown) are written to
`add_exp_10node/data_logs/` and `add_exp_10node/result_logs/`.

---

## Configuration

All tunables live in `parameter_manager_10node.py`:

| Parameter | Meaning |
|-----------|---------|
| `DIM` | number of candidate sites (10) |
| `PILE_RANK_SFGLO` | pile ladder per site: `0 / 15 / 30` |
| `BUDGET`, `COST_3`, `COST_4` | construction budget and constraint cost per site / per pile |
| `INVEST_ALPHA`, `VALUE_OF_*` | weights of investment, detour and waiting time in the objective |
| `BATCH_SIZE`, `NUM_CANDIDATES_SAEA` | real evaluations and candidates per generation |
| `MAX_LS_EVA`, `STEP_MAX_*` | local-search budget and step sizes |

---

## Citation

If you use this code, please cite the paper associated with this repository.

## Contact

Please open an issue for questions or bug reports.
