"""Counterexample-guided planner whose adversary uses several starts (extra test).

Not the method of the paper. The cost functions, the first 8 examples and the settings
are the authors'. Only the attack changes: in each round the same L-BFGS-B search runs
from the last counterexample and from several random initial states, and the worst
answer joins the examples. It stops when that answer is within 0.1 of an example that
is already there, or after 10 rounds.

The plans are stored as method "cg" in their own folder, so that evaluate.py and
restart_adversary.py can read them. The random starts differ from the ones that
restart_adversary.py uses for the check.

Usage: python docker/multistart_planner.py <folder> <mission> <seeds> [starts]
"""
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

import stl_check
from run_satellite import DT, SPECIFICATION_WEIGHT, TIME_STEPS, parse_seeds

from architect.design.optimization import AdversarialLocalOptimizer
from architect.examples.satellite_stl.sat_design_problem import make_sat_design_problem
from architect.examples.satellite_stl.sat_stl_specification import (
    make_sat_rendezvous_specification,
)

ROUNDS, EXAMPLES, TOLERANCE = 10, 8, 0.1


def search(function, start, bounds):
    """The authors' optimiser settings."""
    return minimize(
        function,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 500},
    )


def main():
    folder, mission, seeds = sys.argv[1], int(sys.argv[2]), parse_seeds(sys.argv[3])
    count = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(folder, exist_ok=True)
    problem = make_sat_design_problem(
        SPECIFICATION_WEIGHT, TIME_STEPS, DT, mission_1=mission == 1
    )
    specification = make_sat_rendezvous_specification(mission == 1)
    optimizer = AdversarialLocalOptimizer(problem)
    plan_cost = optimizer.compile_cost_dp(None)
    attack = optimizer.compile_cost_ep(None)
    plan_bounds = problem.design_params.bounds_list
    bounds = problem.exogenous_params.bounds_list
    first_plan = problem.design_params.get_values_np()
    centre = problem.exogenous_params.get_values_np()
    plan_cost(first_plan, centre)  # compile before the clock starts
    attack(first_plan, centre)

    for seed in seeds:
        # Same use of the random key as run_adversarial_local_optimizer.py
        key, _ = jax.random.split(jax.random.PRNGKey(seed))
        _, subkey = jax.random.split(key)
        examples = np.array(
            problem.exogenous_params.sample(subkey, batch_size=EXAMPLES)
        )
        random = np.random.default_rng(1000 + seed)
        plan, worst = first_plan, centre
        start = time.perf_counter()
        for number in range(1, ROUNDS + 1):
            used = len(examples)
            plan = search(lambda p: plan_cost(p, examples), plan, plan_bounds).x
            begins = random.uniform(stl_check.LOWER, stl_check.UPPER, size=(count, 6))
            answers = [
                search(lambda chi: attack(plan, chi), begin, bounds)
                for begin in np.vstack((worst, begins))
            ]
            answer = min(answers, key=lambda a: a.fun)
            worst = answer.x
            if np.linalg.norm(examples - worst, axis=1).min() < TOLERANCE:
                break
            examples = np.vstack((examples, worst))
        seconds = time.perf_counter() - start

        trace, effort = problem.simulator(jnp.array(plan), jnp.array(worst))
        times = jnp.linspace(0.0, TIME_STEPS * DT, trace.shape[0])
        signal = jnp.vstack((times.reshape(1, -1), trace.T))
        result = {
            "mission": mission,
            "method": "cg",
            "adversary_starts": count + 1,
            "seed": seed,
            "robustness_authors": float(specification(signal)[1, 0]),
            "cost": float(-answer.fun),
            "effort": float(effort),
            "opt_time": seconds,
            "rounds": number,
            "population": used,
        }
        name = os.path.join(folder, f"m{mission}_cg_{seed}")
        np.savez(name + ".npz", dp=plan, ep=worst, trace=trace)
        with open(name + ".json", "w", encoding="utf-8") as stream:
            json.dump(result, stream)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
