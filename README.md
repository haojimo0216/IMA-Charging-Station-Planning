# IMA: Informed Memetic Algorithm for Charging Station Planning under Expensive Traffic Simulation

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/simulator-SUMO-009900.svg)](https://sumo.dlr.de/)
[![V2Sim](https://img.shields.io/badge/model-V2Sim-informational.svg)](https://github.com/fmy-xfk/v2sim)

Reference implementation of **IMA**, an informed memetic algorithm for the joint siting and sizing
of electric-vehicle (EV) charging stations, where every candidate layout is scored by a microscopic
traffic–charging simulation.

---

## 1. The optimisation problem

Let $\mathcal{N}_c$ be a set of candidate sites. A layout is a vector
$x \in \{0,1,2\}^{N_c}$, where $x_i = 0$ means *no station*, and $x_i \in \{1,2\}$ selects a
station with an intermediate or the maximum number of charging piles. The objective is a weighted
social cost evaluated by the simulator:

$$\min_{x}\;\; \alpha\,C_{\text{inv}}(x) \;+\; \beta\,\bar{W}(x) \;+\; \gamma\,\bar{T}(x)
\qquad \text{s.t.}\qquad C_{\text{inv}}(x) \le B ,$$

where $C_{\text{inv}}$ is the amortised construction cost, $\bar{W}$ and $\bar{T}$ are the mean EV
waiting time and detour time returned by the traffic–charging simulation, and $B$ is the
construction budget. Each evaluation of $F(x)$ therefore requires a full day of microscopic
simulation, which makes the problem a **computationally expensive black-box optimisation** with a
very limited evaluation budget.

---

## 2. The IMA algorithm

IMA is a memetic framework that couples a surrogate-assisted evolutionary search with
simulation-knowledge-driven local refinement, and closes the loop by feeding simulation knowledge
back into the population. Three components cooperate:

| Component | Stage | Mechanism |
|-----------|-------|-----------|
| **ESA-GA**<br>*Ensemble Surrogate-Assisted GA* | Global exploration | A genetic algorithm whose fitness landscape is approximated by an **ensemble surrogate** (Gaussian process + random forest + multilayer perceptron). Candidates are screened by the surrogate and only a small batch is evaluated by the real simulator each generation; the ensemble is retrained on the growing evaluation database, so the surrogate becomes progressively more faithful. |
| **SKLS**<br>*Simulation Knowledge-guided Local Search* | Local refinement | Starting from the top-$K$ elites of ESA-GA, SKLS perturbs the pile counts of **key stations identified from simulation-derived knowledge** — stations with long queues, low utilisation, or neighbouring sites — instead of searching the whole neighbourhood blindly. |
| **KFM**<br>*Knowledge Feedback Mechanism* | Information transfer | Extracts reusable search knowledge from the refined elites (which sites matter, how capacity should be redistributed) and regenerates the initial population of the next ESA-GA round, transferring simulation evidence from the local stage back to the global stage. |

**Two-fidelity encoding.** Station siting (binary) and station sizing (pile count) are handled at two
granularities, so that the expensive evaluation is spent on the siting pattern first and on the
capacity allocation second.

**Search schedule.** The three components run in an alternating loop:

```
initial population  →  ESA-GA (explore)  →  SKLS (refine top-K elites)  →  KFM (feedback)
                    ↑                                                              │
                    └──────────────────────────────────────────────────────────────┘
                       repeat until the evaluation budget E is exhausted
```

This closed loop lets a scarce simulation budget be reused: every expensive run produces both an
objective value and operational knowledge (waiting time, utilisation) that guides the next search
round.

---

## 3. What is in this repository

| Path | Content |
|------|---------|
| `sim_10nodes/Algorithm/IMA.py` | **Main implementation**: ESA-GA, SKLS, KFM, two-fidelity encoding, the surrogate ensemble, and the wall-clock profiler. |
| `sim_10nodes/sim_main/sim_algorithm_main/sim_single.py` | Single simulation run (traffic + charging + power coupling). |
| `sim_10nodes/sim_main/sim_algorithm_main/SAEA_FIT_PARRELL.py` | Parallel evaluation wrapper used during population evaluation. |
| `sim_10nodes/sim_main/sim_algorithm_main/SAEA_FIT_NO_PARRELL.py` | Serial evaluation wrapper used by the local search. |
| `sim_10nodes/sim_main/sim_algorithm_main/sim/` | Simulation kernel (traffic, charging stations, power grid, statistics, plotting). |
| `parameter_manager_10node.py` | All tunable parameters: budget, pile ladder, cost weights, surrogate batch size, local-search budget. |
| `path_manager.py` | Dataset and output directories. |
| `sim_10nodes/sim_main/sim_algorithm_main/cases/std_37nodes/` | 10-candidate-site instance: 37-node road network, grid model, slow-charging stations, one day of EV demand. |

**Instance.** 10 candidate sites (CS1–CS10), pile ladder $\{0, 15, 30\}$, 3 000 EVs over one day at a
15-min simulation step. The objective's cost weights, the construction budget and the surrogate or
local-search budgets are all exposed in `parameter_manager_10node.py`, so a different instance is
configured by editing one file.

---

## 4. Installation

* Python >= 3.9
* [SUMO](https://sumo.dlr.de/docs/Installing.html), which provides `traci`, `sumolib` and `libsumo`
  (not available on PyPI); add `%SUMO_HOME%\tools` to `PYTHONPATH`.

```bash
pip install -r requirements.txt
```

`requirements.txt` also installs `feasytools` and `fpowerkit`, which the simulation kernel imports.

Smoke test (SUMO must be on `PYTHONPATH`, since the simulator imports `sumolib` at load time):

```bash
python -c "import sim_10nodes.Algorithm.IMA"
```

---

## 5. Quick start

Run from the project root so that `parameter_manager_10node` and `path_manager` are importable:

```bash
python -m sim_10nodes.Algorithm.IMA
```

The entry point is at the end of `sim_10nodes/Algorithm/IMA.py`:

```python
run_IMA = RunIMA(seed=1, ev_count=3000, max_evaluations=2000, nodes=10)
best_ind, best_f = run_IMA.run()
```

Per-generation fitness, the incumbent layout and a wall-clock breakdown of each stage
(population simulation, surrogate training, candidate generation, local refinement) are written to
`add_exp_10node/`.

---

## 6. Configuration

| Parameter | Meaning |
|-----------|---------|
| `DIM` | number of candidate sites (10) |
| `PILE_RANK_IMA` | pile ladder per site: `0 / 15 / 30` |
| `BUDGET`, `COST_3`, `COST_4` | budget and constraint cost per station / per pile |
| `INVEST_ALPHA`, `VALUE_OF_TIME`, `VALUE_OF_WAIT_TIME`, `VALUE_OF_TRAVEL_TIME` | weights of the investment, waiting-time and detour-time terms |
| `BATCH_SIZE`, `NUM_CANDIDATES_SAEA`, `POPULATION_SIZE_SAEA` | real evaluations and candidates per generation |
| `ELITE_NUM_IMA`, `TOP_K_IMA`, `MAX_LS_EVA`, `STEP_MAX_ADDS`, `STEP_MAX_MINUS` | elite transfer and local-search budget |

---

## 7. References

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
