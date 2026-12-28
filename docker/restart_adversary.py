"""Give the authors' adversary other starting points (extra analysis, not in the paper).

The planner always starts the adversary's gradient ascent at the centre of the set of
initial states (then at its last answer). Here the same cost function and the same
L-BFGS-B settings start from random points, against the stored plans. The answers are
checked with stl_check.py.

Usage: python docker/restart_adversary.py <folder> <mission> <seeds> [starts] [methods]
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

import stl_check
from run_satellite import DT, SPECIFICATION_WEIGHT, TIME_STEPS, parse_seeds

from architect.design.optimization import AdversarialLocalOptimizer
from architect.examples.satellite_stl.sat_design_problem import make_sat_design_problem


def main():
    folder, mission, seeds = sys.argv[1], int(sys.argv[2]), parse_seeds(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    methods = sys.argv[5].split(",") if len(sys.argv) > 5 else ["cg", "nl64"]
    problem = make_sat_design_problem(
        SPECIFICATION_WEIGHT, TIME_STEPS, DT, mission_1=mission == 1
    )
    attack = AdversarialLocalOptimizer(problem).compile_cost_ep(None)
    bounds = problem.exogenous_params.bounds_list
    centre = problem.exogenous_params.get_values_np()
    starts = np.random.default_rng(7).uniform(
        stl_check.LOWER, stl_check.UPPER, size=(count, 6)
    )
    records = []
    for method in methods:
        for seed in seeds:
            data = np.load(os.path.join(folder, f"m{mission}_{method}_{seed}.npz"))
            answers = [
                minimize(
                    lambda chi, plan=data["dp"]: attack(plan, chi),
                    start,
                    method="L-BFGS-B",
                    jac=True,
                    bounds=bounds,
                    options={"maxiter": 500},
                ).x
                for start in np.vstack((centre, starts))
            ]
            states = stl_check.simulate(data["dp"], np.array(answers))[0]
            margin = stl_check.check_samples(states)[mission]
            records.append(
                {
                    "method": method,
                    "seed": seed,
                    "centre": float(margin[0]),
                    "restarts": margin[1:].tolist(),
                }
            )
        rows = [r for r in records if r["method"] == method]
        print(
            f"mission {mission}, {method}: satisfied against the adversary started at "
            f"the centre {sum(r['centre'] > 0 for r in rows)}/{len(rows)}, "
            f"against all of {count} random starts "
            f"{sum(min(r['restarts']) > 0 for r in rows)}/{len(rows)}, "
            f"mean over plans and starts "
            f"{np.mean([np.mean(np.array(r['restarts']) > 0) for r in rows]):.3f}",
            flush=True,
        )
    with open(os.path.join(folder, f"restarts_m{mission}.json"), "w") as stream:
        json.dump(records, stream, indent=1)


if __name__ == "__main__":
    main()
