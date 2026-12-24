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

`requirements.txt` also installs `feasytools` and `fpowerkit`, which the simulator core depends on.

Smoke test (needs SUMO as well, because the simulator imports `sumolib` at load time):

```bash
python -c "import sim_10nodes.Algorithm.IMA"
```

---

## Quick start

Run from the project root so that `parameter_manager_10node` and `path_manager` are importable:

```bash
python -m sim_10nodes.Algorithm.IMA
```

The entry point is at the bottom of `sim_10nodes/Algorithm/IMA.py`:

```python
run_IMA = RunIMA(seed=1, ev_count=3000, max_evaluations=2000, nodes=10)
best_ind, best_f = run_IMA.run()
```

Logs (per-generation fitness, best solution, timing breakdown) are written to
`add_exp_10node/data_logs/` and `add_exp_10node/result_logs/`.

---

## Configuration

All tunables live in `parameter_manager_10node.py`:

| Parameter | Meaning |
|-----------|---------|
| `DIM` | number of candidate sites (10) |
| `PILE_RANK_IMA` | pile ladder per site: `0 / 15 / 30` |
| `BUDGET`, `COST_3`, `COST_4` | construction budget and constraint cost per site / per pile |
| `INVEST_ALPHA`, `VALUE_OF_*` | weights of investment, detour and waiting time in the objective |
| `BATCH_SIZE`, `NUM_CANDIDATES_SAEA` | real evaluations and candidates per generation |
| `MAX_LS_EVA`, `STEP_MAX_*` | local-search budget and step sizes |

---

## References

The following works can be used as references for developing the simulation model:

- Qian et al. (2025). [**V2Sim**](https://github.com/fmy-xfk/v2sim).
  *IEEE Transactions on Smart Grid*.
  [DOI](https://doi.org/10.1109/TSG.2025.3560976)

- Abibou et al. (2026). Hybrid deep reinforcement learning for optimizing
  electric vehicle charging station placement: Multi agent-based
  simulations using real-world data.
  *Sustainable Cities and Society*, 144, 107398.
  [DOI](https://doi.org/10.1016/j.scs.2026.107398)

- Bedogni et al. (2016). An Integrated Simulation Framework to Model
  Electric Vehicle Operations and Services.
  *IEEE Transactions on Vehicular Technology*, 65(8), 5900–5917.
  [DOI](https://doi.org/10.1109/TVT.2015.2453125)

- Liu et al. (2024). Bayesian optimization for battery electric vehicle
  charging station placement by agent-based demand simulation.
  *Applied Energy*, 375, 123975.
  [DOI](https://doi.org/10.1016/j.apenergy.2024.123975)

---

## Citation

If you use this code, please cite the paper associated with this repository.

## Contact

Please open an issue for questions or bug reports.
