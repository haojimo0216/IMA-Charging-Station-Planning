# IMA: Informed Memetic Algorithm for Charging Station Planning

[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![SUMO](https://img.shields.io/badge/simulator-SUMO-009900.svg)](https://sumo.dlr.de/)

IMA optimises the siting and sizing of electric-vehicle charging stations when every candidate
layout has to be scored by a microscopic traffic–charging simulation. A layout is a vector
$x \in \{0,1,2\}^{N_c}$ over the candidate sites (no station / intermediate / maximum number of
piles), and the objective is a weighted social cost — construction investment plus EV waiting and
detour time — subject to a construction budget. This repository provides the **10-3k-37node**
instance (10 candidate sites, 3 000 EVs, a 37-node road network) together with the Yancheng and
Panyu road-network cases; networks for other regions can be built from OpenStreetMap data.

## Method

IMA is a memetic algorithm that alternates global search, local refinement and feedback:

- **ESA-GA** (global search) — a genetic algorithm driven by an ensemble surrogate (GP + random
  forest + MLP). Only a small batch of candidates per generation is evaluated by the simulator, and
  the ensemble is retrained on the growing evaluation database.
- **SKLS** (local refinement) — adjusts the pile counts of key stations identified from
  simulation knowledge, i.e. stations with long queues, low utilisation, or neighbouring sites.
- **KFM** (feedback) — transfers the refined elites and their operational knowledge back into the
  initial population of the next ESA-GA round.

The three stages repeat until the evaluation budget is exhausted.

## Repository

| Path | Content |
|------|---------|
| `sim_10nodes/Algorithm/IMA.py` | Main implementation (ESA-GA, SKLS, KFM, surrogate ensemble) |
| `sim_main/sim_algorithm_main/sim_single.py` | Single simulation run |
| `sim_main/sim_algorithm_main/SAEA_FIT_*.py` | Parallel / serial evaluation wrappers |
| `sim_main/sim_algorithm_main/sim/` | Simulation kernel (traffic, charging, grid) |
| `sim_main/sim_algorithm_main/cases/std_37nodes/` | 10-site instance: 37-node network, grid, EV demand |
| `cases/Yancheng/`, `cases/Panyu/` | Yancheng and Panyu road-network cases (SUMO net, poly, grid, FCS/SCS, demand) |
| `parameter_manager_10node.py` | All tunable parameters |

The instance uses a pile ladder of $\{0, 15, 30\}$ and simulates one day at a 15-min step.

## Install and run

Python >= 3.9 and [SUMO](https://sumo.dlr.de/docs/Installing.html) are required. SUMO supplies
`traci`, `sumolib` and `libsumo`; since `libsumo` is not built for Windows the code falls back to
`traci` there automatically.

Install SUMO with either of these options:

```bash
pip install eclipse-sumo                     # recommended: binaries + Python API, no admin rights
```

or install the official SUMO package from <https://sumo.dlr.de/docs/Installing.html> (Windows
installer / apt / brew). The code locates SUMO automatically: it uses the `SUMO_HOME` environment
variable if it is set, otherwise the `sumo` module installed by `eclipse-sumo`. If you install SUMO
manually and prefer to configure it yourself, set `SUMO_HOME` and add `%SUMO_HOME%\tools` to
`PYTHONPATH` (and `%SUMO_HOME%\bin` to `PATH`).

```bash
pip install -r requirements.txt        # includes feasytools, fpowerkit, pyproj, cvxpy, ecos
python -m sim_10nodes.Algorithm.IMA    # run from the project root
```

A smoke test without running the optimiser: `python -c "import sim_10nodes.Algorithm.IMA"`.
Results (fitness, incumbent layout, per-stage timings) are written to `add_exp_10node/`.

## Configuration

Budget, pile ladder, cost weights and the surrogate / local-search budgets are all set in
`parameter_manager_10node.py`; dataset and output paths are set in `path_manager.py`.

## References

- Qian et al. (2025). [**V2Sim**](https://github.com/fmy-xfk/v2sim). *IEEE Transactions on Smart
  Grid*. [DOI](https://doi.org/10.1109/TSG.2025.3560976)

- Abibou et al. (2026). Hybrid deep reinforcement learning for optimizing electric vehicle charging
  station placement: Multi agent-based simulations using real-world data. *Sustainable Cities and
  Society*, 144, 107398. [DOI](https://doi.org/10.1016/j.scs.2026.107398)

- Bedogni et al. (2016). An Integrated Simulation Framework to Model Electric Vehicle Operations and
  Services. *IEEE Transactions on Vehicular Technology*, 65(8), 5900–5917.
  [DOI](https://doi.org/10.1109/TVT.2015.2453125)

- Liu et al. (2024). Bayesian optimization for battery electric vehicle charging station placement
  by agent-based demand simulation. *Applied Energy*, 375, 123975.
  [DOI](https://doi.org/10.1016/j.apenergy.2024.123975)

## Citation

If you use this code, please cite the paper associated with this repository. Questions and bug
reports are welcome via issues.
