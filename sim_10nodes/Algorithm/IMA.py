import datetime
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import argparse
import numpy as np
import random
import time
from math import sqrt, log, exp
import math
import xml.etree.ElementTree as ET
import os

os.environ["PYTHONUNBUFFERED"] = "1"
import argparse
from sim_10nodes.sim_main.sim_algorithm_main.SAEA_FIT_NO_PARRELL import FitnessLS


def str2bool(v):
    """Parse a boolean value from a command-line string."""
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("true", "1", "yes", "y", "t")


import sys
import random
import copy
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import qmc, norm
from sim_10nodes.sim_main.sim_algorithm_main.SAEA_FIT_PARRELL import FitnessEVCL
from path_manager import CASE_10nodes, BASE_DIR, LOG_FIT_DIR_10, LOG_DIR_10
import parameter_manager_10node as PARA



# ============================================================
# Wall-clock profiling for IMA (exclusive, non-overlapping)
# ============================================================
import csv
import functools
from contextlib import contextmanager
from pathlib import Path

TIME_COMPONENTS = (
    "Parallel population simulation",
    "Serial local-search simulation",
    "Surrogate training",
    "Candidate generation",
    "Local refinement overhead",
    "Feedback operations",
    "Other overhead",
)


class IMATiming:
    """Exclusive elapsed time accounting: nested sections are never double-counted."""

    def __init__(self):
        self.elapsed = {name: 0.0 for name in TIME_COMPONENTS}
        self.calls = {name: 0 for name in TIME_COMPONENTS}
        self.stack = []
        self.start = time.perf_counter()
        self.finished = None

    @contextmanager
    def measure(self, category):
        started = time.perf_counter()
        frame = {"children": 0.0}
        self.stack.append(frame)
        try:
            yield
        finally:
            inclusive = time.perf_counter() - started
            self.stack.pop()
            exclusive = max(0.0, inclusive - frame["children"])
            self.elapsed[category] += exclusive
            self.calls[category] += 1
            if self.stack:
                self.stack[-1]["children"] += inclusive

    def wrap(self, category, function):
        @functools.wraps(function)
        def profiled(*args, **kwargs):
            with self.measure(category):
                return function(*args, **kwargs)
        return profiled

    def finish(self):
        self.finished = time.perf_counter()
        total = self.finished - self.start
        measured = sum(self.elapsed[name] for name in TIME_COMPONENTS[:-1])
        self.elapsed["Other overhead"] = max(0.0, total - measured)
        return total

    def write_csv(self, algorithm, success=True):
        total = self.finish()
        output_dir = Path(LOG_FIT_DIR_10) / "IMA" / "timing"
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = (
            f"seed{algorithm.seed}_ev{algorithm.ev_count}_"
            f"budget{algorithm.max_evaluations}_"
            f"{datetime.datetime.now():%Y%m%d_%H%M%S_%f}"
        )

        breakdown_path = output_dir / f"timing_breakdown_{run_id}.csv"
        with breakdown_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Component", "Wall-clock time (s)", "Percentage (%)", "Calls"])
            for category in TIME_COMPONENTS:
                writer.writerow([
                    category,
                    f"{self.elapsed[category]:.6f}",
                    f"{100 * self.elapsed[category] / total:.6f}" if total else "0.000000",
                    self.calls[category] if category != "Other overhead" else "",
                ])
            writer.writerow(["Total", f"{total:.6f}", "100.000000", ""])

        history_path = output_dir / "timing_runs.csv"
        metadata = ["Run ID", "Seed", "Vehicle count", "Nodes", "Max evaluations", "Succeeded"]
        fields = metadata + [
            column
            for category in (*TIME_COMPONENTS, "Total")
            for column in (f"{category} (s)", f"{category} (%)")
        ]
        row = {
            "Run ID": run_id,
            "Seed": algorithm.seed,
            "Vehicle count": algorithm.ev_count,
            "Nodes": algorithm.nodes,
            "Max evaluations": algorithm.max_evaluations,
            "Succeeded": int(bool(success)),
        }
        for category in (*TIME_COMPONENTS, "Total"):
            seconds = total if category == "Total" else self.elapsed[category]
            row[f"{category} (s)"] = f"{seconds:.6f}"
            row[f"{category} (%)"] = f"{100 * seconds / total:.6f}" if total else "0.000000"

        write_header = not history_path.exists() or history_path.stat().st_size == 0
        with history_path.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        with history_path.open("r", encoding="utf-8-sig", newline="") as f:
            runs = [r for r in csv.DictReader(f) if r.get("Succeeded") == "1"]
        average_path = output_dir / "timing_average.csv"
        with average_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Component", "Mean wall-clock time (s)",
                "Mean percentage (%)", "Runs",
            ])
            for category in (*TIME_COMPONENTS, "Total"):
                n = len(runs)
                mean_seconds = sum(float(r[f"{category} (s)"]) for r in runs) / n if n else 0.0
                mean_pct = sum(float(r[f"{category} (%)"]) for r in runs) / n if n else 0.0
                writer.writerow([category, f"{mean_seconds:.6f}", f"{mean_pct:.6f}", n])

        print(f"\n[Timing] Run CSV: {breakdown_path}", file=sys.__stdout__)
        print(f"[Timing] All runs CSV: {history_path}", file=sys.__stdout__)
        print(f"[Timing] Mean CSV: {average_path}", file=sys.__stdout__)


def profile_ima_run(run_method):
    @functools.wraps(run_method)
    def decorated(self, *args, **kwargs):
        self._timing = IMATiming()
        # Acquisition/selection also belongs to candidate generation.
        original_selector = globals()["kriging_believer_batch"]
        globals()["kriging_believer_batch"] = self._timing.wrap(
            "Candidate generation", original_selector
        )
        succeeded = False
        try:
            result = run_method(self, *args, **kwargs)
            succeeded = True
            return result
        finally:
            globals()["kriging_believer_batch"] = original_selector
            self._timing.write_csv(self, success=succeeded)
    return decorated


def continuous_to_ternary(x):
    if x < 1 / 3:
        return 0
    elif x < 2 / 3:
        return 1
    else:
        return 2


# ---------------------------
# Utilities for mixed variables
# ---------------------------
class Space:
    """
    Mixed-variable search space specification and encoding helpers.
    variables: list of dicts each with:
      - name: str
      - type: 'continuous' or 'categorical' or 'integer'
      - bounds: (low, high) for continuous/integer OR list of categories for categorical
      - transform: optional callable to transform real->model (e.g., log) (not used here but hookable)
    Example:
      [
        {'name':'x1','type':'continuous','bounds':(-5,5)},
        {'name':'x2','type':'integer','bounds':(0,10)},
        {'name':'cat','type':'categorical','bounds':['red','green','blue']}
      ]
    """

    def __init__(self, variables):
        self.vars = variables
        # Build continuous bounds array for continuous/integer encoded into reals
        self.cont_indices = []
        self.cat_indices = []
        self.cat_sizes = []
        self.names = []
        self.init_weight = [0.5, 0.25, 0.25]
        for i, v in enumerate(self.vars):
            self.names.append(v.get('name', f'var{i}'))
            if v['type'] in ('continuous', 'integer'):
                self.cont_indices.append(i)
            elif v['type'] == 'categorical':
                self.cat_indices.append(i)
                self.cat_sizes.append(len(v['bounds']))
            else:
                raise ValueError("Unsupported var type: " + str(v['type']))
        # Create encoders for categorical values to one-hot
        if len(self.cat_indices) > 0:
            categories = [self.vars[i]['bounds'] for i in self.cat_indices]
            self._ohe = OneHotEncoder(categories=categories, sparse=False, handle_unknown='error')
            # Fit requires example rows; create identity-coded rows
            sample = []
            for cats in categories:
                sample.append([cats[0]])
            # Actually call fit with cartesian product? Simpler: use categories param only, sklearn will handle fit when transform used.
            # We'll call fit with minimal dummy to set categories from parameter via OneHotEncoder(categories=...)
            self._ohe.fit(np.array([[cats[0] for cats in categories]]))
        else:
            self._ohe = None

    def dim_cont(self):
        return len(self.cont_indices)

    def dim_ohe(self):
        return sum(self.cat_sizes) if self.cat_sizes else 0

    def encode(self, x):
        """
        x: list or dict of variable values in user form.
        Returns a 1D numpy array: continuous parts then one-hot encoded categorical parts.
        For integers, encode as continuous but round when decoding.
        """
        if isinstance(x, dict):
            vals = [x[name] for name in self.names]
        else:
            vals = x
        cont = []
        cats = []
        for i, v in enumerate(self.vars):
            if v['type'] in ('continuous', 'integer'):
                lo, hi = v['bounds']
                cont.append(float(vals[i]))
            else:
                cats.append([vals[i]])
        cont = np.array(cont) if len(cont) > 0 else np.empty((0,))
        if self._ohe is not None:
            ohe = self._ohe.transform(np.array(cats).T.reshape(1, -1))[0] if len(cats) > 0 else np.empty((0,))
            # Note: OneHotEncoder expects shape (n_samples, n_features); our usage is a little tricky: we instead build manually below
            # Simpler: manually encode categories
            ohe = []
            for idx in self.cat_indices:
                categories = self.vars[idx]['bounds']
                val = vals[idx]
                vec = [1.0 if val == c else 0.0 for c in categories]
                ohe.extend(vec)
            ohe = np.array(ohe) if len(ohe) > 0 else np.empty((0,))
        else:
            ohe = np.empty((0,))
        return np.concatenate([cont, ohe])

    def decode(self, z):
        """
        z: encoded 1D array
        returns list of original-typed values (integers are rounded/clipped)
        """
        cont_len = self.dim_cont()
        cont = z[:cont_len] if cont_len > 0 else np.array([])
        ohe = z[cont_len:] if len(z) > cont_len else np.array([])
        out = []
        ci = 0
        oi = 0
        for i, v in enumerate(self.vars):
            if v['type'] in ('continuous', 'integer'):
                val = cont[ci]
                ci += 1
                lo, hi = v['bounds']
                # clip
                val = float(np.clip(val, lo, hi))
                if v['type'] == 'integer':
                    val = int(round(val))
                out.append(val)
            else:
                # reconstruct categorical from one-hot block
                cats = v['bounds']
                size = len(cats)
                block = ohe[oi:oi + size]
                oi += size
                if len(block) == 0:
                    out.append(cats[0])
                else:
                    idx = int(np.argmax(block))
                    out.append(cats[idx])
        return out

    def sample_lhs(self, n, seed=None):
        """
        Mixed-variable Latin Hypercube Sampling.

        Continuous vars -> integer mapping after LHS
        Integer vars -> discrete mapping after LHS
        Categorical vars -> stratified random mapping
        All variables are returned as integer arrays
        """

        rng = np.random.default_rng(seed)

        cont_n = self.dim_cont()

        # ==================================
        # ==================================
        if cont_n > 0:

            sampler = qmc.LatinHypercube(
                d=cont_n,
                seed=rng
            )

            uni = sampler.random(n=n)

            cont = np.zeros((n, cont_n), dtype=np.int64)

            for j, idx in enumerate(self.cont_indices):

                var = self.vars[idx]
                lo, hi = var['bounds']

                int_lo = int(np.ceil(lo))
                int_hi = int(np.floor(hi))

                if int_lo > int_hi:
                    raise ValueError(
                        f"Variable {idx} has no integer values within bounds [{lo}, {hi}]"
                    )

                levels = int_hi - int_lo + 1

                values = (
                        np.floor(uni[:, j] * levels).astype(np.int64)
                        + int_lo
                )

                cont[:, j] = np.clip(
                    values,
                    int_lo,
                    int_hi
                )

        else:
            cont = np.empty((n, 0), dtype=np.int64)

        # ==================================
        # ==================================
        if len(self.cat_indices) > 0:

            cat_sampler = qmc.LatinHypercube(
                d=len(self.cat_indices),
                seed=rng
            )

            cat_uni = cat_sampler.random(n=n)

            ohe = np.zeros(
                (n, self.dim_ohe()),
                dtype=np.int64
            )

            col_start = 0

            for j, idx in enumerate(self.cat_indices):
                categories = self.vars[idx]['bounds']
                size = len(categories)

                cat_idx = np.floor(
                    cat_uni[:, j] * size
                ).astype(np.int64)

                cat_idx = np.clip(
                    cat_idx,
                    0,
                    size - 1
                )

                ohe[
                    np.arange(n),
                    col_start + cat_idx
                ] = 1

                col_start += size

        else:
            ohe = np.empty((n, 0), dtype=np.int64)

        # ==================================
        # ==================================
        result = np.hstack([cont, ohe]).astype(np.int64)

        assert result.dtype == np.int64

        return result

    def unequal_bin_sampling(self, num_candidate, random_seed=None):
        """
        Random sampling over [0,1] with unequal three-bin splitting
        :param n_samples: total sample count
        :param bin_ratios: ratios of the three bins (must sum to 1)
        :param random_seed: optional random seed
        :return: sampled values as 1-D array
        """
        if self.init_weight is None:
            bin_ratios = [0.6, 0.2, 0.2]
        if not np.isclose(sum(self.init_weight), 1):
            raise ValueError("Bin ratios must sum to 1")
        if len(self.init_weight) != 3:
            raise ValueError("Exactly 3 bin ratios are required")

        if random_seed is not None:
            np.random.seed(random_seed)

        lst = np.random.choice(
            PARA.PILE_RANK_ENCODE,
            size=num_candidate,
            p=[0.6, 0.2, 0.2]
        ).tolist()

        return np.array(lst)

    def compute_cost(self, x):
        cost = 0
        for v in x:
            if v != 0:
                cost += PARA.COST_3 + PARA.PILE_RANK_IMA[v] * PARA.COST_4
        return cost

    def sample_station_type(self):
        num = random.choice(PARA.PILE_RANK_ENCODE)
        return num

    def generate_solution(self, k):
        x = [0] * PARA.DIM
        idx = random.sample(range(PARA.DIM), k)
        for i in idx:
            x[i] = self.sample_station_type()
        return x

    def adjust_cost(self, x):
        while self.compute_cost(x) > 1.1 * PARA.BUDGET:
            idx = [i for i in range(PARA.DIM) if x[i] != 0]
            if not idx:
                break
            i = random.choice(idx)

            if x[i] == 2:
                x[i] = 1
            else:
                x[i] = 0

        while self.compute_cost(x) < 0.3 * PARA.BUDGET:
            idx = [i for i in range(PARA.DIM) if x[i] == 0]
            if not idx:
                break
            i = random.choice(idx)
            x[i] = self.sample_station_type()

        return x

    def generate_pool(self, N):
        pool = []

        for _ in range(5 * N):
            k = random.choice([1, 50])
            x = self.generate_solution(k)
            x = self.adjust_cost(x)

            pool.append(x)

        return pool

    # def split_by_cost(self, pool):
    #     low, mid, high, infeasible = [], [], [], []
    #
    #     for x in pool:
    #         c = self.compute_cost(x)
    #
    #         if c <= PARA.BUDGET:
    #             if c < PARA.BUDGET_LOW:
    #                 low.append(x)
    #             elif c < PARA.BUDGET_HIGH:
    #                 mid.append(x)
    #             else:
    #                 high.append(x)
    #         else:
    #             infeasible.append(x)
    #
    #     return low, mid, high, infeasible

    def hamming_distance(self, x1, x2):
        return sum(a != b for a, b in zip(x1, x2))

    def diversity_filter(self, pop, threshold=2):
        result = []
        for x in pop:
            if all(self.hamming_distance(x, y) >= threshold for y in result):
                result.append(x)
        return result

    # def initialize_population(self, N, seed, weight=None):
    #     if weight is None:
    #         weight = [0.3, 0.4, 0.3]
    #     pool = self.generate_pool(N)
    #     random.seed(seed)
    #     low, mid, high, infeasible = self.split_by_cost(pool)
    #
    #     def sample(lst, k):
    #         return random.sample(lst, min(len(lst), k))
    #
    #     pop = []
    #     pop += sample(low, int(weight[0] * N))
    #     pop += sample(mid, int(weight[1] * N))
    #     pop += sample(high, int(weight[2] * N))
    #
    #     infeasible.sort(key=lambda x: self.compute_cost(x) - PARA.BUDGET)
    #     pop += infeasible[:max(1, int(0.1 * N))]
    #
    #     pop = self.diversity_filter(pop)
    #
    #     return pop[:N]

    def initialize_population_random(self, N, seed=None):
        """
        Fully random population initialization:
          1. Each candidate site independently picks {0,1,2} (none / medium / large station)
          2. Strictly satisfies budget constraint compute_cost(x) <= PARA.BUDGET
          3. If over budget, downgrade random deployed sites (2->1->0) until feasible
          4. No forced top-up for cheap solutions; low-cost diversity is preserved
        """
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        pop = []
        seen = set()

        try:
            single_max_cost = PARA.COST_3 + PARA.PILE_RANK_IMA[2] * PARA.COST_4
        except Exception:
            single_max_cost = 1.0

        max_attempts = max(200, 50 * N)
        attempts = 0

        while len(pop) < N and attempts < max_attempts:
            attempts += 1

            x = [random.choice(PARA.PILE_RANK_ENCODE) for _ in range(PARA.DIM)]

            max_downgrade = int(PARA.BUDGET / max(single_max_cost, 1e-9)) + PARA.DIM
            safe_guard = 0
            while self.compute_cost(x) > PARA.BUDGET and safe_guard < max_downgrade:
                idx_built = [i for i in range(PARA.DIM) if x[i] > 0]
                if not idx_built:
                    break
                i = random.choice(idx_built)
                if x[i] == 2:
                    x[i] = 1
                else:   # x[i] == 1
                    x[i] = 0
                safe_guard += 1

            if self.compute_cost(x) > PARA.BUDGET:
                continue

            key = tuple(x)
            if key not in seen:
                seen.add(key)
                pop.append(x)

        while len(pop) < N:
            x = [random.choice(PARA.PILE_RANK_ENCODE) for _ in range(PARA.DIM)]
            while self.compute_cost(x) > PARA.BUDGET:
                idx_built = [i for i in range(PARA.DIM) if x[i] > 0]
                if not idx_built:
                    break
                i = random.choice(idx_built)
                x[i] -= 1
            pop.append(x)

        return pop

# ---------------------------
# Surrogate ensemble
# ---------------------------
class SurrogateEnsemble:
    """
    Trains a GP, RandomForest and MLP surrogate, then stacks them by cross-validated performance (or fit weights).
    Supports predicting mean and std (where only GP gives std; other models we estimate via residuals).
    Multi-fidelity: if data contains 'fidelity' column (0..F-1), we train separate surrogates per fidelity and stack.
    """

    def __init__(self, gp_kernel=None, rf_params=None, mlp_params=None, gp_opts=None, random_state=None):
        self.gp_kernel = gp_kernel or (ConstantKernel(1.0) * Matern(nu=2.5) + WhiteKernel(1e-6))
        self.rf_params = rf_params or {'n_estimators': 100, 'random_state': random_state}
        self.mlp_params = mlp_params or {'hidden_layer_sizes': (100, 100), 'max_iter': 500,
                                         'random_state': random_state}
        self.gp_opts = gp_opts or {'normalize_y': True, 'n_restarts_optimizer': 2}
        self.random_state = random_state

        # models
        self.gp = None
        self.rf = None
        self.mlp = None
        self.weights = None  # stacking weights [w_gp, w_rf, w_mlp] sum to 1

    def fit(self, X_train, y_train, X_validation, y_validation):
        """
        X: 2D numpy array
        y: 1D numpy array
        here 2D means storage shape (n_samples, n_features), NOT the physical decision-variable dims.
        """
        # Fit GP
        try:
            self.gp = GaussianProcessRegressor(kernel=self.gp_kernel, **self.gp_opts)
            self.gp.fit(X_train, y_train)
        except Exception as e:
            # fallback: simpler kernel
            self.gp = None

        # Fit RF
        try:
            self.rf = RandomForestRegressor(**self.rf_params)
            self.rf.fit(X_train, y_train)
        except Exception:
            self.rf = None

        # Fit MLP
        try:
            self.mlp = MLPRegressor(**self.mlp_params)
            self.mlp.fit(X_train, y_train)
        except Exception:
            self.mlp = None

        # Determine stacking weights based on OOB/cv-ish performance approximated by train residuals
        preds = []
        if self.gp is not None:
            gp_pred = self.gp.predict(X_validation)
            preds.append(gp_pred)
        else:
            preds.append(np.zeros_like(y_validation))
        if self.rf is not None:
            rf_pred = self.rf.predict(X_validation)
            preds.append(rf_pred)
        else:
            preds.append(np.zeros_like(y_validation))
        if self.mlp is not None:
            mlp_pred = self.mlp.predict(X_validation)
            preds.append(mlp_pred)
        else:
            preds.append(np.zeros_like(y_validation))

        preds = np.vstack(preds)

        mse = np.mean((preds - y_validation.reshape(1, -1)) ** 2, axis=1) + 1e-12
        inv = 1.0 / mse
        w = inv / np.sum(inv)
        self.weights = w

    def predict(self, X, return_std=True):
        """
        Returns: mu (n,), sigma (n,)
        Combines GP mean + RF + MLP by weights. For sigma, uses GP std if available; else estimate residual std across ensemble.
        Returns predicted mean mu and std sigma
        """
        n = X.shape[0]
        preds = []
        if self.gp is not None:
            mu_gp, sigma_gp = self.gp.predict(X, return_std=True)
            preds.append(mu_gp)

        else:
            mu_gp = np.zeros(n)
            sigma_gp = np.ones(n) * 1e6
            preds.append(mu_gp)
        if self.rf is not None:
            preds.append(self.rf.predict(X))
        else:
            preds.append(np.zeros(n))
        if self.mlp is not None:
            preds.append(self.mlp.predict(X))
        else:
            preds.append(np.zeros(n))

        preds = np.vstack(preds)  # (3,n)
        if self.weights is None:
            w = np.ones(preds.shape[0]) / preds.shape[0]
        else:
            w = self.weights
        mu = np.dot(w, preds)
        # sigma: combine gp std with residual estimate
        if return_std:
            # residuals between ensemble members => approx uncertainty
            residuals = preds - mu

            var_est = np.mean(residuals ** 2, axis=0)
            gp_var = sigma_gp ** 2
            sigma = np.sqrt(w[0] * gp_var + (1 - w[0]) * var_est + 1e-12)
            return mu, sigma
        else:
            return mu, None


# ---------------------------
# Acquisition functions (EI, UCB) and batch (greedy q-EI via Kriging Believer)
# ---------------------------
def expected_improvement(mu, sigma, y_best, xi=0.01):
    sigma = np.maximum(sigma, 1e-12)
    z = (mu - y_best - xi) / sigma
    ei = (mu - y_best - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma == 0.0] = 0.0
    return ei


def ucb(mu, sigma, kappa=2.576):
    return mu + kappa * sigma


def compute_cost(x):
    cost = 0
    for v in x:
        if v != 0:
            cost += PARA.COST_3 + PARA.PILE_RANK_IMA[v] * PARA.COST_4
    return cost


def compute_cost_batch(cand):
    # cand shape: (N, 10)
    cost = np.zeros(len(cand))
    cost += (cand == 1).sum(axis=1) * (PARA.COST_3 + PARA.PILE_RANK_IMA[1] * PARA.COST_4)
    cost += (cand == 2).sum(axis=1) * (PARA.COST_3 + PARA.PILE_RANK_IMA[2] * PARA.COST_4)
    return cost


def judge_budget_high(x):
    cost = compute_cost(x)
    if cost > PARA.BUDGET:
        return True
    else:
        return False


def compute_violation(cand):
    costs = compute_cost_batch(cand)
    g = np.maximum(0, costs - PARA.BUDGET)
    return g


class LocalSearchEVCS:
    def __init__(self,
                 simulate,
                 budget,
                 max_outer_iter=10,
                 DELTA_MAX=20,
                 ADD_PILES_MAX=10,
                 GAMMA=1.0,
                 BETA=0.08,
                 ALPHA=0.5,
                 patience=1,
                 fitness_path="",
                 epsilon=1e-3,
                 max_inner_iter=10,
                 max_ls_eva=100,
                 max_eva=1000,
                 log_file=""):
        self.BETA = BETA
        self.ALPHA = ALPHA
        self.gamma = None
        self.min_pile = None
        self.beta = None
        self.alpha = None
        self.max_pile = None
        self.sim_dict = {}
        self.cost_func = compute_cost_ls
        self.simulate = simulate
        self.budget = budget
        self.max_outer_iter = max_outer_iter
        self.max_inner_iter = max_inner_iter
        self.DELTA_MAX = DELTA_MAX
        self.ADD_PILES_MAX = ADD_PILES_MAX
        self.GAMMA = GAMMA
        self.patience = patience
        self.epsilon = epsilon
        self.fitness_path = fitness_path
        self.max_eva = max_eva
        self.max_ls_eva = max_ls_eva
        self.log_file = log_file

    # =====================================================
    # Save Log
    # =====================================================

    def save_log(
            self,
            evaluation_count,
            generation_best,
            history_best,
            best_solution
    ):

        with open(self.log_file, 'a') as f:
            f.write(

                "-,"

                f"{evaluation_count},"

                f"{generation_best},"

                f"{history_best},"

                f"\"{best_solution}\"\n"

            )
    def class_rho(self, rho):
        arr_rho = np.array(rho)
        idx_high = np.where(arr_rho >= 0.8)[0]
        idx_mid = np.where((arr_rho > 0.3) & (arr_rho < 0.8))[0]
        idx_low = np.where(arr_rho <= 0.3)[0]
        return idx_low, idx_mid, idx_high

    def construct_ind(self, num_lst, index_lst, len_lst):
        result = np.zeros(len_lst)
        result[index_lst] = num_lst
        return result

    def construct_have_zero(self, n, A, B):
        C = np.zeros(n, dtype=np.array(A).dtype)
        C[B] = A
        return C

    def _simulate_timed(self, x):
        with self.timing.measure("Serial local-search simulation"):
            return self.simulate(x)

    def local_search_full(self,
                          x,
                          W,
                          rho,
                          fit,
                          sum_travel_time,
                          no_zero_indices,
                          len_candidate,
                          n_min,
                          once_eva_count,
                          fit_his,
                          ind_his):
        self.save_log(
            "Local Search",
            fit,
            fit_his,
            ind_his
        )
        best_x = x.copy()
        no_improve_global = 0
        x_cons = self.construct_ind(x, no_zero_indices, len_candidate)
        # with open(self.fitness_path, 'a') as f:
        #     f.write(
        #         f"\nRefine local search individual:{x_cons} \n")
        start_time = time.time()
        real_eva_count = 0
        add_piles_ind = []
        for outer in range(self.max_outer_iter):
            print(f"[SKLS] outer iteration {outer + 1}/{self.max_outer_iter}")
            old_fit = fit
            # =========================
            # =========================
            sys.stdout = sys.__stdout__
            print("[SKLS] Step A: charger-removal phase")
            step_minus = [0 for _ in range(len(x))]
            #
            x_reduce = x.copy()
            if 0 in W:
                x_indices = [i for i in range(len(x))]
                # gain_minus = {
                #     c: ((1 - rho[c]) ** self.GAMMA) / ((W[c] + 1e-6) * (x[c] + 1))
                #     for c in x_indices
                # }
                # gain_minus = {
                #     c:
                #         ((1 - rho[c]) ** self.GAMMA)
                #         * np.exp(-self.BETA * W[c])
                #         / (x[c] + 1)
                #
                #     for c in x_indices
                # }
                gain_minus = {
                    c:
                        ((1 - rho[c]) ** self.GAMMA)
                        * (x[c] - n_min) / max(x[c], 1)

                    for c in x_indices
                }
                # x_old = x
                no_zero_indices_first = no_zero_indices.copy()
                while True and outer == 0:
                    x_indices = [i for i in range(len(x))]
                    # gain_minus = {
                    #     c: ((1 - rho[c]) ** self.GAMMA) / ((W[c] + 1e-6) * (x[c] + 1))
                    #     for c in x_indices
                    # }
                    # gain_minus = {
                    #     c:
                    #         ((1 - rho[c]) ** self.GAMMA)
                    #         * np.exp(-self.BETA * W[c])
                    #         / (x[c] + 1)
                    #
                    #     for c in x_indices
                    # }
                    gain_minus = {
                        c:
                            ((1 - rho[c]) ** self.GAMMA)
                            * (x[c] - n_min) / max(x[c], 1)

                        for c in x_indices
                    }
                    # x_sorted = sorted(x_indices, key=lambda b: gain_minus[b])
                    no_zero_indices_lst_update = []
                    minus_lst = []
                    for k in range(len(x)):
                        if W[k] > 0:
                            delta = 0
                        elif rho[k] == 0:
                            delta = x[k]
                            no_zero_indices_lst_update.append(k)
                        else:
                            redundancy = (x[k] - n_min) / max(x[k], 1)

                            score = (
                                    ((1 - rho[k]) ** self.GAMMA)
                                    * np.exp(-self.BETA * W[k])
                                    * redundancy
                            )
                            delta = int(round(self.DELTA_MAX * score))

                            delta = max(1, delta)
                            delta = min(delta, x[k] - n_min)
                        minus_lst.append(delta)

                    x_try_init = [e - r for e, r in zip(x, minus_lst)]
                    x_try = [x for x in x_try_init if x != 0]

                    for s in sorted(no_zero_indices_lst_update, reverse=True):
                        del no_zero_indices_first[s]

                    x_try_rec = self.construct_ind(x_try, no_zero_indices_first, len_candidate)
                    x_try_rec = [int(x) for x in x_try_rec]

                    if str(x_try_rec) in self.sim_dict.keys():
                        (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                    else:
                        fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                        real_eva_count += 1

                        self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)

                    sys.stdout = sys.__stdout__
                    current_cost = self.cost_func(x)
                    if fit_try > fit:
                        x, W, rho, fit, no_zero_indices, sum_travel_time = x_try, wait_lst_try, rho_try, fit_try, no_zero_indices_first, sum_travel_time_try
                        if fit > fit_his:
                            fit_his = fit
                            ind_his = x
                        self.save_log(
                            once_eva_count + real_eva_count,
                            fit,
                            fit_his,
                            ind_his
                        )
                        if (
                                once_eva_count + real_eva_count >= self.max_eva
                                or real_eva_count >= self.max_ls_eva
                        ):
                            return x, W, rho, fit, no_zero_indices, real_eva_count
                    else:
                        if (
                                once_eva_count + real_eva_count >= self.max_eva
                                or real_eva_count >= self.max_ls_eva
                        ):
                            return x, W, rho, fit, no_zero_indices, real_eva_count
                        break

                while True and outer >= 1:
                    x_indices = [i for i in range(len(x))]
                    # gain_minus = {
                    #     c: ((1 - rho[c]) ** self.GAMMA) / ((W[c] + 1e-6) * (x[c] + 1))
                    #     for c in x_indices
                    # }
                    # gain_minus = {
                    #     c:
                    #         ((1 - rho[c]) ** self.GAMMA)
                    #         * np.exp(-self.BETA * W[c])
                    #         / (x[c] + 1)
                    #
                    #     for c in x_indices
                    # }
                    gain_minus = {
                        c:
                            ((1 - rho[c]) ** self.GAMMA)
                            * (x[c] - n_min) / max(x[c], 1)

                        for c in x_indices
                    }
                    x_sorted = sorted(x_indices, key=lambda b: gain_minus[b])
                    no_zero_indices_lst_update = []
                    minus_lst = []
                    for k in range(len(x)):
                        if W[k] > 0:
                            delta = 0
                        elif rho[k] == 0:
                            delta = x[k]
                            no_zero_indices_lst_update.append(k)
                        elif x[k] == n_min:
                            delta = 0
                        elif k in add_piles_ind:
                            delta = 0
                        else:
                            can_remove = x[k] - n_min
                            delta = min(1, can_remove)
                        minus_lst.append(delta)

                    x_try_init = [e - r for e, r in zip(x, minus_lst)]
                    x_try = [x for x in x_try_init if x != 0]

                    for s in sorted(no_zero_indices_lst_update, reverse=True):
                        del no_zero_indices_first[s]

                    x_try_rec = self.construct_ind(x_try, no_zero_indices_first, len_candidate)
                    x_try_rec = [int(x) for x in x_try_rec]

                    if str(x_try_rec) in self.sim_dict.keys():
                        (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                    else:
                        fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                        real_eva_count += 1
                        self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)

                    if fit_try > fit:
                        x, W, rho, fit, no_zero_indices, sum_travel_time = x_try, wait_lst_try, rho_try, fit_try, no_zero_indices_first, sum_travel_time_try
                        if fit > fit_his:
                            fit_his = fit
                            ind_his = x
                        self.save_log(
                            once_eva_count + real_eva_count,
                            fit,
                            fit_his,
                            ind_his
                        )
                        if (
                                once_eva_count + real_eva_count >= self.max_eva
                                or real_eva_count >= self.max_ls_eva
                        ):
                            return x, W, rho, fit, no_zero_indices, real_eva_count
                    else:
                        if (
                                once_eva_count + real_eva_count >= self.max_eva
                                or real_eva_count >= self.max_ls_eva
                        ):
                            return x, W, rho, fit, no_zero_indices, real_eva_count
                        break

                    zero_indexes = [i for i, val in enumerate(wait_lst_try) if val == 0]
                    min_indexes_x = [i for i, val in enumerate(x_try) if val == n_min]
                    for idx in min_indexes_x:
                        if idx in zero_indexes:
                            zero_indexes.remove(idx)
                    for idx in zero_indexes:
                        if idx in add_piles_ind:
                            zero_indexes.remove(idx)
                    if not zero_indexes:
                        break

                x_indices = [i for i in range(len(x))]
                # if outer == 0:
                #     x_indices = [i for i in range(len(x))]
                # else:
                #     x_indices = add_piles_ind
                #     add_piles_ind = []

                # gain_minus = {
                #     c: ((1 - rho[c]) ** self.GAMMA) / ((W[c] + 1e-6) * (x[c] + 1))
                #     for c in x_indices
                # }
                # gain_minus = {
                #     c:
                #         ((1 - rho[c]) ** self.GAMMA)
                #         * np.exp(-self.BETA * W[c])
                #         / (x[c] + 1)
                #
                #     for c in x_indices
                # }
                gain_minus = {
                    c:
                        ((1 - rho[c]) ** self.GAMMA)
                        * (x[c] - n_min) / max(x[c], 1)

                    for c in x_indices
                }
                sorted_keys = sorted(gain_minus, key=lambda d: gain_minus[d], reverse=True)

                for j in sorted_keys:
                    find_flag = True
                    step_minus_log = []
                    while find_flag:

                        redundancy = (x[j] - n_min) / max(x[j], 1)

                        score = (
                                ((1 - rho[j]) ** self.GAMMA)
                                * np.exp(-self.BETA * W[j])
                                * redundancy
                        )

                        # if x[j] > n_min[j] and W[j] == 0 and rho[j] < 0.5:
                        if x[j] > n_min:
                            if j in add_piles_ind or outer == 0:
                                if rho[j] == 0:
                                    delta = x[j] - n_min
                                elif not step_minus_log:
                                    delta = int(round(self.DELTA_MAX * score))

                                    delta = max(1, delta)
                                    delta = min(delta, x[j] - n_min)

                                else:
                                    log_1 = step_minus_log[-1]
                                    if log_1[1] is False and log_1[0] > 1:
                                        delta = log_1[0] // 2
                                    elif log_1[1] is True and log_1[0] > 1:
                                        # gain_minus = {
                                        #     c:
                                        #         ((1 - rho[c]) ** self.GAMMA)
                                        #         * np.exp(-self.BETA * W[c])
                                        #         / (x[c] + 1)
                                        #
                                        #     for c in x_indices
                                        # }
                                        gain_minus = {
                                            c:
                                                ((1 - rho[c]) ** self.GAMMA)
                                                * (x[c] - n_min) / max(x[c], 1)

                                            for c in x_indices
                                        }
                                        redundancy = (x[j] - n_min) / max(x[j], 1)

                                        score = (
                                                ((1 - rho[j]) ** self.GAMMA)
                                                * np.exp(-self.BETA * W[j])
                                                * redundancy
                                        )
                                        delta = int(round(self.DELTA_MAX * score))

                                        delta = max(1, delta)
                                        delta = min(delta, x[j] - n_min)
                                    else:
                                        delta = 1
                            else:
                                delta = 1
                            x_try = x.copy()
                            x_try[j] -= delta
                            x_try_rec = self.construct_ind(x_try, no_zero_indices, len_candidate)
                            x_try_rec = [int(x) for x in x_try_rec]

                            sys.stdout = sys.__stdout__

                            if str(x_try_rec) in self.sim_dict.keys():
                                (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                            else:
                                fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                                real_eva_count += 1
                                self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)

                            sys.stdout = sys.__stdout__

                            # if np.sum(wait_lst_try) <= np.sum(W):
                            current_cost = self.cost_func(x)
                            if fit_try > fit:
                                x, W, rho, fit, sum_travel_time = x_try, wait_lst_try, rho_try, fit_try, sum_travel_time_try
                                if fit > fit_his:
                                    fit_his = fit
                                    ind_his = x
                                self.save_log(
                                    once_eva_count + real_eva_count,
                                    fit,
                                    fit_his,
                                    ind_his
                                )
                                if (
                                        once_eva_count + real_eva_count >= self.max_eva
                                        or real_eva_count >= self.max_ls_eva
                                ):
                                    return x, W, rho, fit, no_zero_indices, real_eva_count
                                step_minus[j] += delta
                                step_minus_log.append((delta, True))

                            else:
                                if (
                                        once_eva_count + real_eva_count >= self.max_eva
                                        or real_eva_count >= self.max_ls_eva
                                ):
                                    return x, W, rho, fit, no_zero_indices, real_eva_count
                                # if not step_minus_log and delta != 1:
                                #     step_minus_log.append((delta, False))
                                #     continue
                                # elif not step_minus_log and delta == 1:
                                #     step_minus_log.append((delta, False))
                                #     break
                                # elif step_minus_log[-1][1] is False and step_minus_log[-1][0] != 1:
                                #     step_minus_log.append((delta, False))
                                #     continue
                                # else:
                                #     step_minus_log.append((delta, False))
                                #     break
                                if delta != 1:
                                    step_minus_log.append((delta, False))
                                    continue
                                else:
                                    if not step_minus_log and delta == 1:
                                        break
                                    # elif step_minus_log[-1][1] is False and step_minus_log[-2][1] is True  and step_minus_log[-1][0] == 1:
                                    elif step_minus_log[-1][1] is False and step_minus_log[-1][0] == 1:
                                        pass
                                        step_minus_log.append((delta, False))
                                        break
                                    else:
                                        step_minus_log.append((delta, False))


                        elif W[j] > 0 or x[j] == n_min:
                            break

                # if x_old == x:
            resource_pool = np.sum(x_reduce) - np.sum(x)
            current_cost = self.cost_func(x)
            remaining_budget = self.budget - current_cost
            resource_pool += remaining_budget / PARA.COST_4
            resource_pool = math.floor(resource_pool)

            # =========================
            # =========================
            if np.sum(W) != 0 and resource_pool > 0:
                W_no_zero_ind = []
                for idx, num in enumerate(W):
                    if num != 0:
                        W_no_zero_ind.append(idx)
                x_list = [x[i] for i in W_no_zero_ind]
                if np.sum(x_list) >= PARA.MAX_PILES * len(W_no_zero_ind):
                    break
                ls_no_improve_flag = False

                times = 0
                station_log = []
                while np.sum(W) != 0 and resource_pool > 0 and times < 50:

                    W_no_zero_ind = []
                    for idx, num in enumerate(W):
                        if num != 0:
                            W_no_zero_ind.append(idx)
                    x_list = [x[i] for i in W_no_zero_ind]
                    if np.sum(x_list) >= PARA.MAX_PILES * len(W_no_zero_ind):
                        break

                    times = times + 1
                    # candidates = sorted(range(len(x)), key=lambda i: -(W[i] * rho[i]))
                    candidates = sorted([i for i in range(len(x)) if W[i] != 0], key=lambda i: -(W[i] * rho[i]))
                    sys.stdout = sys.__stdout__
                    if ls_no_improve_flag:
                        x_try = x.copy()
                        resource_pool_copy = resource_pool
                        for a in station_log:
                            while resource_pool_copy >= 1:
                                if x_try[a] < PARA.MAX_PILES:
                                    x_try[a] += 1
                                    resource_pool_copy -= 1
                                    break
                                else:
                                    continue
                            if resource_pool_copy == 0:
                                break
                        x_try_rec = self.construct_ind(x_try, no_zero_indices, len_candidate)
                        x_try_rec = [int(x) for x in x_try_rec]
                        sys.stdout = sys.__stdout__
                        if str(x_try_rec) in self.sim_dict.keys():
                            (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                        else:
                            fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                            real_eva_count += 1
                            self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)
                        sys.stdout = sys.__stdout__

                        current_cost = self.cost_func(x)
                        if fit_try > fit:
                            x, W, rho, fit, sum_travel_time = x_try, wait_lst_try, rho_try, fit_try, sum_travel_time_try
                            if fit > fit_his:
                                fit_his = fit
                                ind_his = x
                            self.save_log(
                                once_eva_count + real_eva_count,
                                fit,
                                fit_his,
                                ind_his
                            )
                            if (
                                    once_eva_count + real_eva_count >= self.max_eva
                                    or real_eva_count >= self.max_ls_eva
                            ):
                                return x, W, rho, fit, no_zero_indices, real_eva_count
                            resource_pool = resource_pool_copy
                            ls_no_improve_flag = False
                            station_log = []
                            continue
                        else:
                            if (
                                    once_eva_count + real_eva_count >= self.max_eva
                                    or real_eva_count >= self.max_ls_eva
                            ):
                                return x, W, rho, fit, no_zero_indices, real_eva_count
                            break

                    num = 0
                    for i in candidates:
                        add_success = False
                        step_add_log = []
                        num += 1
                        while not add_success:
                            if W[i] == 0 or x[i] >= PARA.MAX_PILES:
                                break
                            x_try = x.copy()

                            if not step_add_log:
                                score = (
                                        np.log1p(W[i])
                                        * rho[i]
                                        / np.sqrt(x[i] + 1)
                                )

                                step = int(np.ceil(self.ALPHA * score))
                                step = min(
                                    self.ADD_PILES_MAX,
                                    min(step, PARA.MAX_PILES - x[i], resource_pool)
                                )
                            else:
                                log_2 = step_add_log[-1]
                                if log_2[1] is False and log_2[0] > 1:
                                    step = log_2[0] // 2
                                else:
                                    step = 1
                            x_try[i] += step

                            x_try_rec = self.construct_ind(x_try, no_zero_indices, len_candidate)
                            x_try_rec = [int(x) for x in x_try_rec]
                            if str(x_try_rec) in self.sim_dict.keys():
                                (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                            else:
                                fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                                real_eva_count += 1
                                self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)
                            sys.stdout = sys.__stdout__

                            # if np.sum(wait_lst_try) <= np.sum(W):
                            current_cost = self.cost_func(x)
                            if fit_try > fit:
                                x, W, rho, fit = x_try, wait_lst_try, rho_try, fit_try
                                if fit > fit_his:
                                    fit_his = fit
                                    ind_his = x
                                self.save_log(
                                    once_eva_count + real_eva_count,
                                    fit,
                                    fit_his,
                                    ind_his
                                )
                                if (
                                        once_eva_count + real_eva_count >= self.max_eva
                                        or real_eva_count >= self.max_ls_eva
                                ):
                                    return x, W, rho, fit, no_zero_indices, real_eva_count
                                resource_pool -= step
                                station_log = []
                                if i not in add_piles_ind:
                                    add_piles_ind.append(i)
                                break
                            elif fit_try <= fit and num == len(candidates):
                                if (
                                        once_eva_count + real_eva_count >= self.max_eva
                                        or real_eva_count >= self.max_ls_eva
                                ):
                                    return x, W, rho, fit, no_zero_indices, real_eva_count
                                station_log.append(i)
                                ls_no_improve_flag = True
                                break
                            else:
                                if (
                                        once_eva_count + real_eva_count >= self.max_eva
                                        or real_eva_count >= self.max_ls_eva
                                ):
                                    return x, W, rho, fit, no_zero_indices, real_eva_count
                                if step == 1:
                                    station_log.append(i)
                                    break
                                else:
                                    step_add_log.append((step, False))

                    # break
            sys.stdout = sys.__stdout__

            # =========================
            # =========================

            if abs(old_fit - fit) < self.epsilon:
                no_improve_global += 1
            else:
                no_improve_global = 0

            best_x_complete = construct_have_zero(len_candidate, np.array(x), no_zero_indices)

            if no_improve_global >= self.patience:
                current_cost = self.cost_func(x)
                if 0 in rho:
                    no_zero_indices_lst_update = []
                    minus_lst = []
                    no_zero_indices_first = no_zero_indices.copy()

                    for k in range(len(x)):
                        if rho[k] == 0:
                            delta = x[k]
                            no_zero_indices_lst_update.append(k)
                        else:
                            delta = 0
                        minus_lst.append(delta)

                    x_try_init = [e - r for e, r in zip(x, minus_lst)]
                    x_try = [x for x in x_try_init if x != 0]

                    for s in sorted(no_zero_indices_lst_update, reverse=True):
                        del no_zero_indices_first[s]

                    x_try_rec = self.construct_ind(x_try, no_zero_indices_first, len_candidate)
                    x_try_rec = [int(x) for x in x_try_rec]

                    if str(x_try_rec) in self.sim_dict.keys():
                        (fit_try, wait_lst_try, rho_try, sum_travel_time_try) = self.sim_dict[str(x_try_rec)]
                    else:
                        fit_try, wait_lst_try, rho_try, sum_travel_time_try = self._simulate_timed(x_try_rec)
                        real_eva_count += 1
                        self.sim_dict[str(x_try_rec)] = (fit_try, wait_lst_try, rho_try, sum_travel_time_try)

                    sys.stdout = sys.__stdout__
                    if fit_try > fit:
                        if fit > fit_his:
                            fit_his = fit
                            ind_his = x
                        self.save_log(
                            once_eva_count + real_eva_count,
                            fit,
                            fit_his,
                            ind_his
                        )
                        x, W, rho, fit, no_zero_indices, sum_travel_time = x_try, wait_lst_try, rho_try, fit_try, no_zero_indices_first, sum_travel_time_try
                        if (
                                once_eva_count + real_eva_count >= self.max_eva
                                or real_eva_count >= self.max_ls_eva
                        ):
                            return x, W, rho, fit, no_zero_indices, real_eva_count


                end_time = time.time()
                cost = end_time - start_time
                with open(self.fitness_path, 'a') as f:
                    f.write(
                        f"Refine local search | GenBest {best_x_complete}| Best {fit} | Invest Cost {current_cost}| Travel time:{sum_travel_time}| Wait list:{W} | Use radio list:{rho} |Times:{cost}s\n")
                    f.write(f"\n")
                break
        print(f"[SKLS] best solution after local search: {x}")
        print(f"[SKLS] open-site indices: {no_zero_indices}")
        return x, W, rho, fit, no_zero_indices, real_eva_count

    # def generate_candidate_pop(self):
    #     pop = []
    #     return pop
    import numpy as np
    import random
    import copy

    def generate_candidate_pop(
            self,
            best_coarse_sol,
            no_zero_index,
            wait_time,
            utilization,
            neighbor_dict,
            cost_func,
            max_cost,
            pop_size=20
    ):

        # dim = len(best_coarse_sol)
        pop = []

        # =============================
        # =============================
        low_util_th = 0.6
        high_util_th = 0.8
        high_wait_th = 300

        # =============================
        # =============================
        elite_sol = copy.deepcopy(best_coarse_sol)
        pop.append(elite_sol)

        # =============================
        # =============================
        base_sol = copy.deepcopy(best_coarse_sol)
        one_positions = [idx for idx, val in enumerate(base_sol) if val == 1]
        other_nonzero = [idx for idx, val in enumerate(base_sol) if val in (1, 2)]

        if len(one_positions) >= 2 and len(other_nonzero) > 0:
            merge_candidate_cnt = 0
            if len(one_positions) == 2:
                max_merge_sample = 2
            else:
                max_merge_sample = 5
            while merge_candidate_cnt < max_merge_sample and len(one_positions) >= 2:
                merge_two_sol = copy.deepcopy(base_sol)
                a, b = random.sample(one_positions, 2)
                merge_two_sol[a] = min(2, merge_two_sol[a] + merge_two_sol[b])
                merge_two_sol[b] = 0
                if cost_func(merge_two_sol) <= max_cost and not any(np.array_equal(merge_two_sol, p) for p in pop):
                    pop.append(merge_two_sol)
                    merge_candidate_cnt += 1
        max_changes = 1
        # =============================
        # =============================
        for gen in range(pop_size * 10):
            if gen % pop_size == 0 and gen != 0:
                progress = gen / pop_size * 10

                max_changes = max(1, int(2 * progress))  # 4 → 2
            new_sol = copy.deepcopy(best_coarse_sol)

            for i in range(len(new_sol)):
                if wait_time[i] == 0 and utilization[i] == 0:
                    new_sol[i] = 0
            # =============================
            # =============================
            if random.random() < 0.1:
                max_k = min(2, len(no_zero_index))
                k = random.randint(1, max_k)
                idx_lst = np.random.choice(no_zero_index, size=k, replace=False)
                for i in idx_lst:
                    if random.random() < 0.5:
                        new_sol[i] = 0

            else:
                sys.stdout = sys.__stdout__
                # =============================
                # =============================
                num_changes = random.randint(1, max_changes)
                max_pick = len(no_zero_index)
                real_size = min(num_changes, max_pick)
                if real_size <= 0:
                    idx_lst = np.array([])
                else:
                    idx_lst = np.random.choice(no_zero_index, size=real_size, replace=False)
                for i in idx_lst:

                    # =========================
                    # =========================
                    if wait_time[i] == 0 and utilization[i] < low_util_th and new_sol[i] > 0:
                        action = random.choice(["remove", "move", "merge"])

                        if action == "remove":
                            new_sol[i] = 0

                        elif action == "move" and i in neighbor_dict:
                            neighbors = neighbor_dict[i]
                            if neighbors:
                                j = random.choice(neighbors)
                                new_sol[j] = min(2, new_sol[j] + new_sol[i])
                                new_sol[i] = 0

                        elif action == "merge":
                            candidates = [
                                j for j in range(len(no_zero_index))
                                if j != i and wait_time[j] == 0 and utilization[j] < low_util_th and new_sol[j] > 0
                            ]
                            if candidates:
                                j = random.choice(candidates)
                                new_sol[j] = min(2, new_sol[j] + new_sol[i])
                                new_sol[i] = 0

                    # =========================
                    # =========================
                    elif wait_time[i] > high_wait_th or utilization[i] > high_util_th:

                        action = random.choice(["expand_self", "expand_neighbor", "split"])

                        if action == "expand_self":
                            new_sol[i] = min(2, new_sol[i] + 1)

                        elif action == "expand_neighbor" and i in neighbor_dict:
                            neighbors = neighbor_dict[i]
                            if neighbors:
                                j = random.choice(neighbors)
                                new_sol[j] = min(2, new_sol[j] + 1)

                        elif action == "split" and i in neighbor_dict:
                            neighbors = neighbor_dict[i]
                            if neighbors and new_sol[i] > 0:
                                j = random.choice(neighbors)
                                new_sol[i] = max(0, new_sol[i] - 1)
                                new_sol[j] = min(2, new_sol[j] + 1)


                    # =========================
                    # =========================
                    else:
                        if random.random() < 0.3:
                            new_sol[i] = random.choice([0, 1, 2])
            # =============================
            # =============================
            # new_sol = self.repair
            if cost_func(new_sol) <= max_cost and not any(np.array_equal(new_sol, p) for p in pop):
                pop.append(new_sol)
                print(f"[KFM] offspring added to population: {new_sol}")

        return pop


def kriging_believer_batch(model, candidates, batch_size, acq='ei', y_best=None, xi=0.01, kappa=2.576):
    """
    Greedy q-EI approximation: select one candidate at a time, 'fantasize' its value = mu (believer) and update model's
    predicted mean (fast heuristic). Since our SurrogateEnsemble doesn't support fast update, we'll approximate by:
      - For candidate i: compute acquisition (ei or ucb) using current mu/sigma
      - choose top candidate, optionally reduce its sigma to a small value to simulate belief and repeat
    This is a cheap approximation that often works in practice.
    """
    cand = np.array(candidates)
    costs = compute_cost_batch(cand)
    feasible = cand[costs <= PARA.BUDGET]
    infeasible = cand[costs > PARA.BUDGET]
    cost_compute_violation = compute_violation(infeasible)
    if feasible is None or feasible.size == 0:
        mu_feasible = []
        sigma_feasible = []
    else:
        mu_feasible, sigma_feasible = model.predict(feasible, return_std=True)
    if infeasible is None or infeasible.size == 0:
        mu_infeasible = []
        sigma_infeasible = []
    else:
        mu_infeasible, sigma_infeasible = model.predict(infeasible, return_std=True)
    chosen = []
    mu_curr_feasible = np.array(mu_feasible.copy())
    sigma_curr_feasible = sigma_feasible.copy()
    mu_curr_infeasible = np.array(mu_infeasible.copy())
    sigma_curr_infeasible = sigma_infeasible.copy()
    length_chosen = min(len(feasible), batch_size)
    for _ in range(length_chosen):
        if feasible is None:
            break
        if acq == 'ei':
            scores = expected_improvement(mu_curr_feasible, sigma_curr_feasible, y_best, xi=xi)
            # scores_1 = expected_improvement(mu_curr_infeasible, sigma_curr_infeasible, y_best, xi=xi)
        else:
            scores = ucb(mu_curr_feasible, sigma_curr_feasible, kappa=kappa)

        j_index = int(np.argmax(scores))
        # k_index = int(np.argmax(scores_bad))
        chosen.append(feasible[j_index])
        sigma_curr_feasible[j_index] = 1e-6
        mu_curr_feasible[j_index] = mu_curr_feasible[j_index]  # unchanged
        # mask out chosen to avoid repeating
        mu_curr_feasible[j_index] = -1e12  # ensure not chosen again
    print(f"[CandidateSel] {len(chosen)} feasible solutions selected for next stage")
    if batch_size > len(feasible):
        while len(chosen) <= batch_size:
            if acq == 'ei':
                scores_1 = expected_improvement(mu_curr_infeasible, sigma_curr_infeasible, y_best, xi=xi)
            else:
                scores_1 = ucb(mu_curr_infeasible, sigma_curr_infeasible, kappa=kappa)
            scores_bad = scores_1 * np.exp(-cost_compute_violation/PARA.BUDGET)
            print("[CandidateSel] adding infeasible solutions to candidate pool")
            k_index = int(np.argmax(scores_bad))
            chosen.append(infeasible[k_index])
            sigma_curr_infeasible[k_index] = 1e-6
            mu_curr_infeasible[k_index] = mu_curr_infeasible[k_index]  # unchanged
            # mask out chosen to avoid repeating
            mu_curr_infeasible[k_index] = -1e12  # ensure not chosen again
    return chosen


# ---------------------------
# Main EvoFusionUltimate class
# ---------------------------
class EvoFusionUltimate:
    def __init__(self,
                 space,  # Space instance
                 obj_func,  # user-provided function: accepts decoded var list and fidelity (optional)
                 bounds=None,  # legacy: if space is None, allow simple continuous bounds list [[lo,hi],...]
                 pop_size=30,
                 generations=200,
                 init_samples=None,
                 ensemble_train_max=1000,
                 acq_strategy='ei',
                 batch_size=5,
                 gp_retrain_every=2,
                 seed=None,
                 verbose=True,
                 early_stopping_patience=None,
                 fidelity_levels=None,  # list of fidelities if using multi-fidelity
                 constraint_func=None,  # optional: function(x_decoded) -> (feasible:bool, penalty:float)
                 individual_len=10,
                 num_candidates=10,
                 num_cs=10,
                 ls_num=3,
                 fs=None,
                 init_pop=None,
                 cs_piles_rank=None,
                 max_eva=1000,
                 log_file=""
                 ):
        self.evaluation_count = 0
        self.split_radio = (3, 1)
        self.log_file = log_file
        self.ls_solution = None
        self.itr = 1
        self.init_pop = init_pop
        self.new_evaluated = None
        self.LS_num = ls_num
        self.num_cs = num_cs
        self.fitness_file = None
        self.fs = fs
        self.num_candidates = num_candidates
        if space is None and bounds is not None:
            # build a simple continuous-only space
            variables = []
            for i, b in enumerate(bounds):
                variables.append({'name': f'x{i}', 'type': 'continuous', 'bounds': b})
            space = Space(variables)
        self.space = space
        self.dim = self.space.dim_cont() + self.space.dim_ohe()
        self.obj_func = obj_func
        self.pop_size = pop_size
        self.generations = generations
        self.init_samples = init_samples or max(pop_size * 3, 30)
        self.ensemble_train_max = ensemble_train_max
        self.acq_strategy = acq_strategy
        self.batch_size = batch_size
        self.gp_retrain_every = gp_retrain_every
        self.individual_len = individual_len
        self.seed = seed
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
        self.verbose = verbose
        self.early_stopping_patience = early_stopping_patience
        self.history = []  # list of dicts: {'x_encoded':..., 'x_decoded':..., 'y':..., 'fidelity':...}
        self.ensemble = None
        self.cs_piles_rank = cs_piles_rank
        self.max_eva = max_eva
        self.fidelity_levels = fidelity_levels

        self.constraint_func = constraint_func

        self.gp_kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(self.dim), nu=2.5) + WhiteKernel(1e-6)

        # =====================================================
        # Save Log
        # =====================================================

    def save_log(
            self,
            generation,
            generation_best,
            history_best,
            best_solution
    ):

        with open(self.log_file, 'a') as f:
            f.write(

                f"{generation},"

                f"{self.evaluation_count},"

                f"{generation_best},"

                f"{history_best},"

                f"\"{best_solution}\"\n"

            )
    # -------------------------
    # History & evaluation
    # -------------------------
    def _record(self, x_enc, y, fidelity=0):
        x_dec = self.space.decode(x_enc)
        self.history.append({'x_encoded': np.array(x_enc), 'x_decoded': x_dec, 'y': float(y), 'fidelity': fidelity})

    def _evaluate_timed(self, x_enc, fidelity=0):
        # Parent process wall-clock: includes task dispatch and process-pool waiting.
        with self.timing.measure("Parallel population simulation"):
            return self._evaluate(x_enc, fidelity=fidelity)

    def _evaluate(self, x_enc, fidelity=0):
        """Decode and call user obj_func. obj_func can accept (decoded,) or (decoded, fidelity)"""
        x_dec = x_enc
        # for i in range(len(x_enc)):
        #     x_dec.append(self.space.decode(x_enc[i]))
        if self.constraint_func is not None:
            feasible, penalty = self.constraint_func(x_dec)
            if not feasible:
                # large negative reward or penalize
                # We'll return a heavily penalized value; user objective is assumed higher is better
                y = -1e12 + penalty
            else:
                try:
                    y = self.obj_func(x_dec, fidelity) if fidelity is not None else self.obj_func(x_dec)
                except TypeError:
                    y = self.obj_func(x_dec)
        else:
            try:
                y = self.obj_func(x_dec, fidelity) if fidelity is not None else self.obj_func(x_dec)
            except TypeError:
                y = self.obj_func(x_dec)
        return y

    # -------------------------
    # Surrogate building
    # -------------------------
    def _build_ensemble(self, split_ratio=(3, 1)):
        """
        Build surrogate ensemble; split data into train/validation sets.

        Parameters
        ----------
        split_ratio : tuple or str
            Train : validation ratio, e.g. (3,1) or "3:1".
        """

        import numpy as np
        import random

        X = np.array([h['x_encoded'] for h in self.history])
        y = np.array([h['y'] for h in self.history])

        if X.shape[0] == 0:
            return None

        if isinstance(split_ratio, str):
            a, b = map(int, split_ratio.split(":"))
        else:
            a, b = split_ratio

        total = a + b
        n = X.shape[0]

        indices = np.arange(n)
        np.random.shuffle(indices)

        train_size = int(n * a / total)

        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        x_train = X[train_idx]
        y_train = y[train_idx]

        x_validation = X[val_idx]
        y_validation = y[val_idx]

        n = x_train.shape[0]
        if n > self.ensemble_train_max:
            # keep top 20% by y and random rest
            idx_sort = np.argsort(y_train)
            top_k = max(int(0.2 * n), 10)
            top_idx = idx_sort[-top_k:]
            remaining = [i for i in range(n) if i not in top_idx]
            random.shuffle(remaining)
            chosen = np.concatenate([top_idx, remaining[:self.ensemble_train_max - top_k]])
            x_train = x_train[chosen]
            y_train = y_train[chosen]

        ens = SurrogateEnsemble(
            gp_kernel=self.gp_kernel,
            random_state=self.seed
        )
        ens.fit(x_train, y_train, x_validation, y_validation)

        self.ensemble = ens
        return ens

    # -------------------------
    # Candidate generation
    # -------------------------
    def _propose_candidates(self, num_candidates=10, pop=None):
        """
        Propose candidate solutions via LHS, crossover+mutation, and elite jittering.

        Returns
        -------
        list of np.ndarray
            Encoded candidate solutions.
        """

        lhs_samples = self.space.sample_lhs(
            num_candidates // 2,
            seed=self.seed
        )

        candidates = [
            row.copy() for row in lhs_samples
        ]

        # Crossover + mutation from population
        # convert pop (list of encoded arrays)
        crossover_list = []
        if len(pop) > 0:
            crossover_list = []
            random.seed(123)
            for _ in range(max(10, num_candidates // 4)):
                p1 = random.choice(pop)
                p2 = random.choice(pop)
                # blend crossover on continuous parts
                cont_len = self.space.dim_cont()
                if cont_len > 0:
                    alpha = np.random.randint(1, cont_len - 1)
                    child_cont = np.concatenate([p1[:alpha], p2[alpha:]])
                else:
                    child_cont = np.array([])
                # categorical: pick from parents
                child_cat = []
                oi = cont_len
                for idx in self.space.cat_indices:
                    size = len(self.space.vars[idx]['bounds'])
                    block1 = p1[oi:oi + size]
                    block2 = p2[oi:oi + size]
                    oi += size
                    # if both have same category, keep; else pick parent's category
                    if np.argmax(block1) == np.argmax(block2):
                        child_cat.extend(block1)
                    else:
                        if random.random() < 0.5:
                            child_cat.extend(block1)
                        else:
                            child_cat.extend(block2)
                child = np.concatenate([child_cont, np.array(child_cat)]) if len(child_cat) > 0 else child_cont

                beta = np.random.uniform(0, 1, size=cont_len)
                mutate_site = [1 if beta[i] < PARA.MUTATE_RADIO_IMA else 0 for i in range(cont_len)]
                mutate_indices = [idx for idx, value in enumerate(mutate_site) if value == 1]
                if mutate_indices is not None:
                    for ind in mutate_indices:
                        if child[ind] == 0 and beta[ind] < 0.5:
                            child[ind] = 1
                        elif child[ind] == 0 and beta[ind] >= 0.5:
                            child[ind] = 2
                        elif child[ind] == 1 and beta[ind] <= 0.7:
                            child[ind] = 0
                        elif child[ind] == 1 and beta[ind] > 0.7:
                            child[ind] = 2
                        elif child[ind] == 2 and beta[ind] <= 0.7:
                            child[ind] = 0
                        elif child[ind] == 2 and beta[ind] > 0.7:
                            child[ind] = 1
                candidates.append(child)
                crossover_list.append(child)
        if len(self.history) > 0:
            LS_list = []
            elites = sorted(
                self.history, key=lambda h: h['y'], reverse=True
            )[:max(1, min(PARA.ELITE_NUM_IMA, len(self.history)))]

            seen = set()

            for e in elites:
                base = e['x_encoded']

                target_num = 5
                max_try = 20
                generated = 0
                tries = 0

                while generated < target_num and tries < max_try:
                    tries += 1
                    cand = base.copy()

                    cont_indices = self.space.cont_indices
                    cont_len = len(cont_indices)

                    if cont_len > 0:
                        k = np.random.choice([1, 2])
                        k = min(k, cont_len)

                        mutate_pos = np.random.choice(
                            cont_indices, size=k, replace=False
                        )

                        for i in mutate_pos:
                            x = cand[i]

                            if x == 0:
                                x = x + 1
                            elif x <= 1:
                                x = x + np.random.choice([1, -1])
                            else:
                                x = x - 1

                            lb, ub = self.space.vars[i]['bounds']
                            cand[i] = np.clip(x, lb, ub)

                    key = tuple(cand.tolist())
                    if key not in seen:
                        seen.add(key)
                        candidates.append(cand)
                        LS_list.append(cand)
                        generated += 1
        uniq = []
        seen = set()
        for c in candidates:
            key = tuple(np.round(c, 6))
            if key not in seen:
                uniq.append(c)
                seen.add(key)
            if len(uniq) >= num_candidates:
                break

        return [np.array(u) for u in uniq]

    # -------------------------
    # Local search candidate generation
    # -------------------------
    def generate_candidate_solutions(self, original):
        """
        Generate all local-neighbour candidates with each value in [0, 2].
        """
        n = len(original)
        candidates = []

        for i in range(n):
            current_val = original[i]
            possible_values = [v for v in [0, 1, 2] if v != current_val]

            for new_val in possible_values:
                new_sol = original.copy()
                new_sol[i] = new_val

                if compute_cost(new_sol) <= PARA.BUDGET:
                    candidates.append(new_sol)

        for i in range(n):
            val_i = original[i]

            if val_i <= 0:
                continue

            for j in range(n):
                if i == j:
                    continue

                val_j = original[j]

                if val_j >= 2:
                    continue

                new_sol = original.copy()
                new_sol[i] -= 1
                new_sol[j] += 1

                if compute_cost(new_sol) <= PARA.BUDGET:
                    candidates.append(new_sol)

        unique_candidates = list({tuple(sol) for sol in candidates})
        unique_candidates = [list(sol) for sol in unique_candidates]

        return unique_candidates

    def split_list_in_chunks(self, lst, chunk_size=30):
        """
        Split a list into chunks of given size.

        :param lst: source list of lists
        :param chunk_size: items per chunk (default 30)
        :return: list of chunks
        """
        return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

    def _propose_candidates_ls(self, num_candidates):
        candidates = []
        num_elites = 10

        if len(self.history) > 0:
            elites = sorted(
                self.history, key=lambda h: h['y'], reverse=True
            )[:max(1, min(num_elites, len(self.history)))]

            seen = set()
            LS_list = []

            for e in elites:
                base = e['x_encoded']

                target_num = 5
                max_try = 20
                generated = 0
                tries = 0

                while generated < target_num and tries < max_try:
                    tries += 1
                    cand = base.copy()

                    cont_indices = self.space.cont_indices
                    cont_len = len(cont_indices)
                    if cont_len > 0:
                        indices = np.nonzero(cand)[0]
                        if len(indices) <= 2:
                            k1 = 1
                        else:
                            k1 = np.random.choice([1, 2])
                        mutate_pos_del = np.random.choice(
                            cont_indices, size=k1, replace=False
                        )
                        for i in mutate_pos_del:
                            cand[i] = 0

                        k = np.random.choice([1, 2])
                        k = min(k, cont_len)

                        mutate_pos = np.random.choice(
                            cont_indices, size=k, replace=False
                        )

                        for i in mutate_pos:
                            x = cand[i]

                            if x == 0:
                                x = x + 1
                            elif x == 1:
                                x = x + np.random.choice([1, -1])
                            else:
                                x = x - 1

                            lb, ub = self.space.vars[i]['bounds']
                            cand[i] = np.clip(x, lb, ub)

                    key = tuple(cand.tolist())
                    if key not in seen:
                        seen.add(key)
                        candidates.append(cand)
                        LS_list.append(cand)
                        generated += 1

            for e in elites:
                base = e['x_encoded']

                target_num = 5
                max_try = 20
                generated = 0
                tries = 0

                while generated < target_num and tries < max_try:
                    tries += 1
                    cand = base.copy()

                    cont_indices = self.space.cont_indices
                    cont_len = len(cont_indices)
                    if cont_len > 0:
                        k = np.random.choice([1, 2])
                        k = min(k, cont_len)

                        mutate_pos = np.random.choice(
                            cont_indices, size=k, replace=False
                        )

                        for i in mutate_pos:
                            x = cand[i]

                            if x == 0:
                                x = x + 1
                            elif x == 1:
                                x = x + np.random.choice([1, -1])
                            else:
                                x = x - 1

                            lb, ub = self.space.vars[i]['bounds']
                            cand[i] = np.clip(x, lb, ub)

                    key = tuple(cand.tolist())
                    if key not in seen:
                        seen.add(key)
                        candidates.append(cand)
                        LS_list.append(cand)
                        generated += 1
        return [np.array(u) for u in candidates[:num_candidates]]

    # -------------------------
    # Main run loop
    # -------------------------
    def select_unique_ls_solutions(self, top_n, top_k):
        """
        Select elite solutions to enter local search.

        Priority:
        1. Prefer station selections never seen before across all runs.
        2. Deduplicate by non-zero position sets.
        3. If fewer than top_k distinct selections exist, supplement with
           previously unseen full capacity configurations.
        4. State persists across run() invocations via instance attributes.

        Only budget-feasible solutions (constraint cost <= BUDGET) are
        eligible; infeasible ones are skipped and the next candidate is used.
        """

        if not hasattr(self, "ls_seen_positions"):
            self.ls_seen_positions = set()

        if not hasattr(self, "ls_seen_solutions"):
            self.ls_seen_solutions = set()

        ind_best_lst = []
        y_best_lst = []

        top_n = sorted(
            top_n,
            key=lambda h: h["y"],
            reverse=True
        )

        current_positions = set()

        # ===============================
        # ===============================
        for h in top_n:

            x_enc = np.asarray(h["x_encoded"])

            # constraint check: encoded values are 0/1/2 (0 = no build,
            # 1 = 15 piles, 2 = 30 piles); skip solutions over budget
            if self.space.compute_cost(x_enc) > PARA.BUDGET:
                continue

            nonzero_pos = tuple(
                i for i, val in enumerate(x_enc)
                if val != 0
            )

            full_solution = tuple(x_enc.tolist())

            if nonzero_pos in self.ls_seen_positions:
                continue

            if nonzero_pos in current_positions:
                continue

            ind_best_lst.append(x_enc.copy())
            y_best_lst.append(h["y"])

            self.ls_seen_positions.add(nonzero_pos)
            self.ls_seen_solutions.add(full_solution)
            current_positions.add(nonzero_pos)

            if len(ind_best_lst) >= top_k:
                break

        # ===============================
        # ===============================
        if len(ind_best_lst) < top_k:

            for h in top_n:

                x_enc = np.asarray(h["x_encoded"])

                if self.space.compute_cost(x_enc) > PARA.BUDGET:
                    continue

                full_solution = tuple(x_enc.tolist())

                if full_solution in self.ls_seen_solutions:
                    continue

                nonzero_pos = tuple(
                    i for i, val in enumerate(x_enc)
                    if val != 0
                )

                ind_best_lst.append(x_enc.copy())
                y_best_lst.append(h["y"])

                self.ls_seen_solutions.add(full_solution)
                self.ls_seen_positions.add(nonzero_pos)

                if len(ind_best_lst) >= top_k:
                    break

        return ind_best_lst, y_best_lst

    def run(self, pop_init=None, real_eva_count=0,fit_his = -10e6, ind_his = None):
        self.evaluation_count = real_eva_count
        start_time = time.time()
        LS_flag = False

        # initialize: sample init_samples via LHS and evaluate (lowest fidelity or fidelity 0)
        if self.itr == 1:
            # x_init = self.space.initialize_population(self.init_samples, self.seed, self.cs_piles_rank)
            x_init = self.space.initialize_population_random(
                    self.init_samples,
                    self.seed
            )
        else:
            x_init = pop_init
            if len(pop_init) < self.pop_size:
                x_init_add = self.space.initialize_population_random(
                    self.init_samples - len(x_init),
                    self.seed
                )
                x_init.extend(x_init_add)
            elif len(x_init) > self.pop_size:
                # score candidates with ensemble
                Xcand = np.array(x_init)
                if self.ensemble is not None:
                    mu, sigma = self.ensemble.predict(Xcand, return_std=True)
                    print("[SAEA] surrogate model fitted")
                else:
                    # fallback: random scoring
                    print("[SAEA] surrogate model not fitted yet, using historical best")
                    mu = np.random.normal(size=Xcand.shape[0])
                    sigma = np.ones_like(mu) * 1.0

                # use acquisition to select batch_size suggestions (q-EI via kriging believer)
                y_hist_best = max(h['y'] for h in self.history)

                chosen = kriging_believer_batch(
                    self.ensemble if self.ensemble is not None else type('A', (), {'predict': lambda *_: (mu, sigma)}),
                    Xcand, batch_size=self.batch_size, acq=self.acq_strategy, y_best=y_hist_best)
                x_init = chosen

        self.fs.iterations = 0
        y = self._evaluate_timed(x_init, fidelity=0)
        self.evaluation_count += len(x_init)
        for ind in y:
            (fitness, x_index) = ind
            self._record(x_init[x_index], fitness, fidelity=0)


        pop = []
        sorted_hist = sorted(self.history, key=lambda h: h['y'], reverse=True)
        for h in sorted_hist[:self.pop_size]:
            pop.append(h['x_encoded'])
        # if not enough elites, sample
        i = 0
        while len(pop) < self.pop_size:
            i += 1
            pop.append(self.space.unequal_bin_sampling(self.num_cs, self.seed + i))

        best = None
        best_y = -np.inf
        no_improve = 0
        ind_best_lst = []
        y_best_lst = []
        for gen in range(1, self.generations + 1):
            generation_fitness = []
            print(f"[SAEA] Generation {gen + 1}/{self.generations}")
            self.seed = self.seed + gen
            self.fs.iteration = gen
            # train ensemble periodically
            if gen % self.gp_retrain_every == 0 or self.ensemble is None:
                try:
                    self._build_ensemble(self.split_radio)
                except Exception as e:
                    if self.verbose:
                        print(f"[SAEA] Ensemble fitting failed at gen {gen}: {e}", file=sys.__stdout__)

            # propose many candidates
            if LS_flag:
                candidates = self._propose_candidates_ls(num_candidates=self.num_candidates)
            else:
                candidates = self._propose_candidates(num_candidates=self.num_candidates, pop=pop)

            # score candidates with ensemble
            Xcand = np.array(candidates)
            if self.ensemble is not None:
                mu, sigma = self.ensemble.predict(Xcand, return_std=True)
                print("[SAEA] surrogate model fitted")
            else:
                # fallback: random scoring
                print("[SAEA] surrogate model not fitted yet, using historical best")
                mu = np.random.normal(size=Xcand.shape[0])
                sigma = np.ones_like(mu) * 1.0

            # use acquisition to select batch_size suggestions (q-EI via kriging believer)
            y_hist_best = max(h['y'] for h in self.history)

            chosen = kriging_believer_batch(
                self.ensemble if self.ensemble is not None else type('A', (), {'predict': lambda *_: (mu, sigma)}),
                Xcand, batch_size=self.batch_size, acq=self.acq_strategy, y_best=y_hist_best)

            evaluated = []
            fit_list_2 = self._evaluate_timed(chosen, fidelity=0)
            self.evaluation_count += len(chosen)
            for indi in fit_list_2:
                (fitness, x_index) = indi
                self._record(chosen[x_index], fitness, fidelity=0)
                evaluated.append((chosen[x_index], fitness))
                generation_fitness.append(fitness)
            self.new_evaluated = evaluated

            # =================================
            # best solution
            # =================================

            generation_best = max(
                generation_fitness
            )
            top_n = sorted(
                self.history,
                key=lambda h: h['y'],
                reverse=True
            )
            first = top_n[0]
            best_ind = first['x_encoded']
            best_fit = first['y']
            if generation_best > fit_his:
                fit_his = first['y']
                ind_his = first['x_encoded']
            # =================================
            # save log
            # =================================

            self.save_log(
                gen,
                generation_best,
                fit_his,
                ind_his
            )

            if self.evaluation_count >= self.max_eva:
                ind_best_lst = []
                y_best_lst = []
                ind_best_lst.append(best_ind)
                y_best_lst.append(best_fit)
                return ind_best_lst, y_best_lst, self.evaluation_count

            # combine with history top and existing pop
            combined = [(h['x_encoded'], h['y']) for h in self.history]

            combined = sorted(combined, key=lambda t: t[1], reverse=True)
            # new pop: elites + some top predicted + some offspring
            n_elite = max(1, int(PARA.ELITES_RADIO * self.pop_size))
            new_pop = [combined[i][0] for i in range(n_elite)]

            # add top predicted mu survivors
            i = 0
            i = n_elite
            while len(new_pop) < int(0.6 * self.pop_size) and i < len(combined):
                cand = combined[i][0]
                if not any(np.allclose(cand, p) for p in new_pop):
                    new_pop.append(cand)
                i += 1

            # fill remaining with crossover + mutation offspring
            while len(new_pop) < self.pop_size:
                p1 = random.choice(new_pop)
                p2 = random.choice(new_pop)
                cont_len = self.space.dim_cont()
                if cont_len > 0:
                    alpha = np.random.randint(1, cont_len - 1)
                    child_cont = np.concatenate([p1[:alpha], p2[alpha:]])
                else:
                    child_cont = np.array([])
                child_cat = []
                oi = cont_len
                for idx in self.space.cat_indices:
                    size = len(self.space.vars[idx]['bounds'])
                    block1 = p1[oi:oi + size]
                    block2 = p2[oi:oi + size]
                    oi += size
                    if np.argmax(block1) == np.argmax(block2):
                        child_cat.extend(block1)
                    else:
                        child_cat.extend(block1 if random.random() < 0.5 else block2)
                child = np.concatenate([child_cont, np.array(child_cat)]) if len(child_cat) > 0 else child_cont
                if cont_len > 0:
                    widths = np.array([self.space.vars[i]['bounds'][1] - self.space.vars[i]['bounds'][0] for i in
                                       self.space.cont_indices])
                    child[:cont_len] = np.clip(child[:cont_len] + np.random.normal(0, 0.05, size=cont_len) * widths,
                                               [self.space.vars[i]['bounds'][0] for i in self.space.cont_indices],
                                               [self.space.vars[i]['bounds'][1] for i in self.space.cont_indices])
                new_pop.append(child)

            pop = new_pop[:self.pop_size]
            self.itr += 1

            # track best

            # ind_best_lst = []
            # y_best_lst = []
            # gen_best = max(self.history, key=lambda h: h['y'])
            # top_n = sorted(self.history, key=lambda h: h['y'], reverse=True)
            # sys.stdout = sys.__stdout__
            # front_fit = None
            # for h in top_n:
            #     if len(ind_best_lst) < TOP_K:
            #         if not any(np.array_equal(h['x_encoded'], x) for x in ind_best_lst):
            #             ind_best_lst.append(h['x_encoded'])
            #             y_best_lst.append(h['y'])
            #             front_fit = h['y']
            #     elif len(ind_best_lst) >= TOP_K and front_fit == h['y']:
            #         if not any(np.array_equal(h['x_encoded'], x) for x in ind_best_lst):
            #             ind_best_lst.append(h['x_encoded'])
            #             y_best_lst.append(h['y'])
            #             front_fit = h['y']
            #     else:
            #         break

            gen_best = max(self.history, key=lambda h: h['y'])
            cost = self.space.compute_cost(gen_best['x_encoded'])
            if gen_best['y'] > best_y + 1e-12:
                best_y = gen_best['y']
                no_improve = 0
            else:
                no_improve += 1
            self.fitness_file = os.path.join(self.fs.o_path, "fitness.txt")
            if no_improve >= self.LS_num:
                LS_flag = True
            if self.verbose:
                elapsed = time.time() - start_time
                with open(self.fitness_file, 'a') as f:
                    f.write(
                        f"Gen {self.itr:03d} | Evaluations {self.evaluation_count} | GenBest {gen_best['x_encoded']}| Invest Cost {cost} | Best {best_y:.6f} | Time {elapsed:.1f}s\n")
            # early stopping
            if gen == self.generations:

                ind_best_lst, y_best_lst = self.select_unique_ls_solutions(
                    self.history,
                    PARA.TOP_K_IMA
                )

                if self.verbose:
                    with open(self.fitness_file, 'a') as f:
                        f.write(
                            f"Early stopping after "
                            f"{no_improve} generations without improvement.\n"
                        )

                break

        return ind_best_lst, y_best_lst, self.evaluation_count


def parse_args_rough():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--candidate_cs_names', type=list,
                        default=PARA.CANDIDATE_CS_NAMES)
    parser.add_argument('--selected_cs_names', type=list, default=[])
    parser.add_argument('--selected_cs_piles', type=list, default=[])
    parser.add_argument('--cs_piles_rank', type=list, default=PARA.PILE_RANK_IMA)
    parser.add_argument('--max_piles', type=int, default=PARA.MAX_PILES)
    parser.add_argument('--min_piles', type=int, default=PARA.MIN_PILES)
    parser.add_argument('--candidate_cs_num', type=int, default=PARA.DIM)
    parser.add_argument('--min_stations', type=int, default=1)
    parser.add_argument('--max_build', type=int, default=PARA.MAX_BUILD)
    parser.add_argument('--max_evaluations', type=int, default=1000)
    parser.add_argument('--max_workers', type=int, default=PARA.MAX_WORKERS)
    parser.add_argument('--sim_day', type=int, default=PARA.SIM_DAY)
    parser.add_argument('--sim_time', type=int, default=PARA.SIM_TIME_END)
    parser.add_argument('--sim_length', type=int, default=PARA.SIM_LENGTH)
    parser.add_argument('--time_limit', type=int, default=PARA.RUN_TIME_LIMIT)
    parser.add_argument('--vehcount', type=int, default=3000)
    parser.add_argument('--seed_num', type=int, default=1)
    parser.add_argument('--d_path', type=str, default=CASE_10nodes)
    parser.add_argument('--o_path', type=str, default="")
    parser.add_argument('--log', type=str, default="fcs,scs,ev,gen,bus")
    parser.add_argument('--btime', type=int, default=PARA.SIM_TIME_BEGIN)
    parser.add_argument('--randomize_pbuy', type=str2bool, default=PARA.RANDOMIZE_PBUY)
    parser.add_argument('--run_name', type=str, default="SAEA_iteration_")

    return parser.parse_args()


def parse_args_refine():
    parser = argparse.ArgumentParser(description='Training Script')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--candidate_cs_names', type=list,
                        default=PARA.CANDIDATE_CS_NAMES)
    parser.add_argument('--selected_cs_names', type=list, default=[])
    parser.add_argument('--selected_cs_piles', type=list, default=[])
    parser.add_argument('--cs_piles_rank', type=list, default=PARA.PILE_RANK_IMA)
    parser.add_argument('--max_piles', type=int, default=PARA.MAX_PILES)
    parser.add_argument('--min_piles', type=int, default=PARA.MIN_PILES)
    parser.add_argument('--candidate_cs_num', type=int, default=PARA.DIM)
    parser.add_argument('--min_stations', type=int, default=1)
    parser.add_argument('--max_build', type=int, default=PARA.MAX_BUILD)
    parser.add_argument('--max_workers', type=int, default=PARA.MAX_WORKERS)
    parser.add_argument('--max_evaluations', type=int, default=1000)

    parser.add_argument('--sim_day', type=int, default=PARA.SIM_DAY)
    parser.add_argument('--sim_time', type=int, default=PARA.SIM_TIME_END)
    parser.add_argument('--sim_length', type=int, default=PARA.SIM_LENGTH)
    parser.add_argument('--time_limit', type=int, default=PARA.RUN_TIME_LIMIT)
    parser.add_argument('--vehcount', type=int, default=3000)
    parser.add_argument('--seed_num', type=int, default=1)
    parser.add_argument('--d_path', type=str,
                        default=CASE_10nodes)

    parser.add_argument('--o_path', type=str, default="")
    parser.add_argument('--fitness_file', type=str, default="")
    parser.add_argument('--log', type=str, default="fcs,scs,ev,gen,bus")
    parser.add_argument('--btime', type=int, default=PARA.SIM_TIME_BEGIN)
    parser.add_argument('--randomize_pbuy', type=str2bool, default=PARA.RANDOMIZE_PBUY)
    parser.add_argument('--run_name', type=str, default="SAEA_iteration_")

    return parser.parse_args()


def delete_zero(my_list):
    new_list = [x for x in my_list if x != 0]
    no_zero_indices = [i for i, val in enumerate(my_list) if val != 0]
    return new_list, no_zero_indices


def scale_lst(my_list):
    low_lst = []
    high_lst = []
    for i in my_list:
        if i == 1:
            low_lst.append(5)
            high_lst.append(50)
        elif i == 2:
            low_lst.append(5)
            high_lst.append(50)
    return low_lst, high_lst


def compute_cost_ls(x):
    return sum(PARA.COST_3 + v * PARA.COST_4 for v in x)


def compute_cost_rough(x):
    cost = 0
    for v in x:
        if v != 0:
            cost += PARA.COST_3 + PARA.PILE_RANK_IMA[v] * PARA.COST_4
    return cost


def construct_have_zero(n, A, B):
    C = np.zeros(n, dtype=np.array(A).dtype)
    C[B] = A
    return C


def refine_to_rough_x(x):
    routh_lst = []
    for x_i in x:
        if x_i == 0:
            routh_lst.append(0)
        elif 0 < x_i <= 25:
            routh_lst.append(1)
        elif 25 < x_i <= 50:
            routh_lst.append(2)
    return routh_lst


class RunIMA:
    def __init__(self, seed, ev_count, max_evaluations, nodes):
        self.seed = seed
        self.ev_count = ev_count
        self.max_evaluations = max_evaluations
        self.nodes = nodes

    @profile_ima_run
    def run(self):
        args_refine = parse_args_refine()
        args_rough = parse_args_rough()

        args_refine.seed = self.seed
        args_rough.seed = self.seed
        args_refine.vehcount = self.ev_count
        args_rough.vehcount = self.ev_count

        args_rough.o_path = os.path.join(
            LOG_DIR_10,
            f"nodes_{self.nodes}_seed_{self.seed}_evcounts_{self.ev_count}",
            "IMA_DATA_LOG",
            f"IMA_max_evaluations_{self.max_evaluations}",
            "IMA_ESA_GA"
        )
        args_refine.o_path = os.path.join(
            LOG_DIR_10,
            f"nodes_{self.nodes}_seed_{self.seed}_evcounts_{self.ev_count}",
            "IMA_DATA_LOG",
            f"IMA_max_evaluations_{self.max_evaluations}",
            "SAEA_SKLS"
        )
        log_o_path = os.path.join(
            LOG_FIT_DIR_10,
            "IMA",
            f"seed_{self.seed}"
        )
        os.makedirs(
            log_o_path,
            exist_ok=True
        )

        timestamp = datetime.datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        log_file = os.path.join(
            log_o_path,
            f"IMA_seed{self.seed}_{timestamp}.csv"
        )

        # initialize csv
        with open(log_file, 'w') as f:

            f.write(
                "generation,"
                "evaluation_count,"
                "generation_best,"
                "history_best,"
                "best_solution\n"
            )
        fs = FitnessEVCL(args_rough)
        fs_ls = FitnessLS(args_refine)
        # Do not monkey-patch FitnessEVCL/FitnessLS methods here.
        # They can be serialized by ProcessPoolExecutor on Windows.
        rank_lst = args_rough.cs_piles_rank
        # build space

        # x_init = [1, 0, 1, 0, 2, 0, 0, 0, 0, 0]
        budget = PARA.BUDGET
        # neighbor_dict = {
        #     0: [1, 2, 3],
        #     1: [0, 3],
        #     2: [0, 3, 4],
        #     3: [0, 2, 4],
        #     4: [3, 5, 6],
        #     5: [2, 3, 4, 9],
        #     6: [3, 4, 8],
        #     7: [6],
        #     8: [9],
        #     9: [5, 8]
        # }

        # xml_path = os.path.join(args_rough.d_path, "candidate_50_Yancheng.xml")

        neighbor_dict = PARA.neighbor_dict

        space = Space(PARA.variables)
        max_itr = PARA.MAX_ITER_OUTER
        fitness_path = os.path.join(args_rough.o_path, "fitness.txt")
        args_refine.fitness_file = fitness_path
        candidates_pop = None

        pop_size = PARA.POPULATION_SIZE_SAEA
        generations_SAEA = PARA.GENERATIONS_SAEA
        init_samples = PARA.INIT_SAMPLES_SAEA
        batch_size = PARA.BATCH_SIZE
        early_stopping_patience = PARA.EARLY_STOPPING_PATIENCE
        num_cs = PARA.DIM
        num_candidates = PARA.NUM_CANDIDATES_SAEA
        ls_num = PARA.LS_NUM_SAEA

        ef = EvoFusionUltimate(space=space,
                               obj_func=fs.black_box_function,
                               pop_size=pop_size,
                               generations=generations_SAEA,
                               init_samples=init_samples,
                               ensemble_train_max=50,
                               acq_strategy='ei',
                               batch_size=batch_size,
                               gp_retrain_every=2,
                               seed=self.seed,
                               verbose=True,
                               early_stopping_patience=early_stopping_patience,
                               num_candidates=num_candidates,
                               num_cs=num_cs,
                               ls_num=ls_num,
                               fs=fs,
                               cs_piles_rank=rank_lst,
                               max_eva=self.max_evaluations,
                               log_file = log_file)

        ef.timing = self._timing
        ef._build_ensemble = self._timing.wrap("Surrogate training", ef._build_ensemble)
        ef._propose_candidates = self._timing.wrap("Candidate generation", ef._propose_candidates)
        ef._propose_candidates_ls = self._timing.wrap("Candidate generation", ef._propose_candidates_ls)
        ef._record = self._timing.wrap("Feedback operations", ef._record)
        ef.save_log = self._timing.wrap("Feedback operations", ef.save_log)

        step_max_minus = PARA.STEP_MAX_MINUS
        step_max_adds = PARA.STEP_MAX_ADDS

        ls = LocalSearchEVCS(
            simulate=fs_ls.black_box_function,
            budget=budget,
            max_outer_iter=max_itr,
            DELTA_MAX=step_max_minus,
            ADD_PILES_MAX=step_max_adds,
            GAMMA=1,
            BETA=0.08,
            ALPHA=10,
            patience=1,
            fitness_path=fitness_path,
            epsilon=1e-3,
            max_eva=self.max_evaluations,
            max_ls_eva=PARA.MAX_LS_EVA,
            log_file=log_file
        )
        ls.timing = self._timing
        ls.local_search_full = self._timing.wrap("Local refinement overhead", ls.local_search_full)
        ls.generate_candidate_pop = self._timing.wrap("Candidate generation", ls.generate_candidate_pop)
        ls.save_log = self._timing.wrap("Feedback operations", ls.save_log)

        best_solution_decode_all = []
        best_wait_lst_all = []
        best_use_radio_all = []
        best_fitness_all = -10e6
        eva_sum = 0
        for itr in range(max_itr):
            ind_best_lst, y_best_lst, two_level_eva_sum = ef.run(candidates_pop, eva_sum, best_fitness_all,
                                                                 best_solution_decode_all)

            if two_level_eva_sum >= self.max_evaluations:
                best_solution = ind_best_lst[0]
                best_fitness = y_best_lst[0]
                if best_fitness > best_fitness_all:
                    best_solution_decode_all = fs_ls.decode_individual(best_solution)
                    best_fitness_all = best_fitness

                with open(fitness_path, 'a') as f:
                    f.write(f"Maximum number of evaluations {self.max_evaluations} has been reached..\n")
                    f.write(
                        f"Best solution:{best_solution_decode_all} | Fitness:{best_fitness_all} \n")
                return best_solution_decode_all, best_fitness_all

            with open(fitness_path, 'a') as f:
                f.write(
                    f"The top-{len(y_best_lst)} fit:{y_best_lst} \n")

            candidates_pop = []
            for idx, ind in enumerate(ind_best_lst):
                x_init = ind
                len_cs = len(x_init)
                x_init_decode = fs_ls.decode_individual(x_init)
                with self._timing.measure("Serial local-search simulation"):
                    fit_avg, wait_list, use_radio_list, travel_time = fs_ls.black_box_function(x_init_decode)
                x_no_zero, no_zero = delete_zero(x_init_decode)
                print(
                    f"[SAEA] initial evaluation: fitness={fit_avg:.4f}, "
                    f"mean wait={np.mean(wait_list):.1f}, mean util={np.mean(use_radio_list):.3f}, "
                    f"travel={travel_time:.1f}")

                rank_lst, _ = delete_zero(x_init)
                # low_list, high_list = scale_lst(rank_lst)
                x_min = PARA.MIN_PILES

                if fit_avg > best_fitness_all:
                    best_solution_decode_all = x_init_decode
                    best_fitness_all = fit_avg
                best_solution, best_wait_lst, best_use_radio, best_fitness, no_zero_indices, real_eva_num_ls_1 = ls.local_search_full(
                    x_no_zero, wait_list,
                    use_radio_list,
                    fit_avg,
                    travel_time,
                    no_zero, len_cs,
                    x_min, two_level_eva_sum, best_fitness_all, best_solution_decode_all)

                best_x_rough = refine_to_rough_x(best_solution)
                best_x_rough_have_zero = construct_have_zero(len_cs, best_x_rough, no_zero_indices)
                best_wait_lst_complete = construct_have_zero(len_cs, best_wait_lst, no_zero_indices)
                best_use_radio_complete = construct_have_zero(len_cs, best_use_radio, no_zero_indices)
                if best_fitness > best_fitness_all:
                    best_solution_all = best_solution
                    best_solution_decode_all = construct_have_zero(len_cs, best_solution, no_zero_indices)
                    best_wait_lst_all = best_wait_lst
                    best_use_radio_all = best_use_radio
                    best_fitness_all = best_fitness

                two_level_eva_sum += real_eva_num_ls_1
                eva_sum = two_level_eva_sum
                if eva_sum >= self.max_evaluations:
                    with open(fitness_path, 'a') as f:
                        f.write(f"Maximum number of evaluations {self.max_evaluations} has been reached.\n")
                        f.write(
                            f"Best solution:{best_solution_decode_all} | Fitness:{best_fitness_all} | Wait time:{best_wait_lst_all} | Use radio:{best_use_radio_all} \n")
                    return best_solution_decode_all, best_fitness_all

                pop = ls.generate_candidate_pop(
                    best_coarse_sol=best_x_rough_have_zero,
                    no_zero_index=no_zero_indices,
                    wait_time=best_wait_lst_complete,
                    utilization=best_use_radio_complete,
                    neighbor_dict=neighbor_dict,
                    cost_func=compute_cost_rough,
                    max_cost=budget
                )
                candidates_pop.extend(pop)

            print(f"[SAEA] candidate pool size: {len(candidates_pop)} solutions")
            if itr == max_itr - 1:
                with open(fitness_path, 'a') as f:
                    f.write(f"Early stopping after generations without improvement.\n")
                    f.write(
                        f"Best solution:{best_solution_decode_all} | Fitness:{best_fitness_all} | Wait time:{best_wait_lst_all} | Use radio:{best_use_radio_all} \n")
                break

        return best_solution_decode_all, best_fitness_all




if __name__ == "__main__":
    run_IMA = RunIMA(seed=1, ev_count=3000, max_evaluations=2000, nodes=10)
    best_ind, best_f = run_IMA.run()

