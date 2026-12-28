"""Run the satellite missions of the paper for a range of random seeds.

The planner, the simulator and the specification are the authors' own code. This
script only chooses the settings of each method and stores the plans:

  cg    counterexample-guided optimisation: 8 examples, at most 10 rounds
  nl64  NLopt with domain randomisation: 64 examples, 1 round
  nl32  the same with 32 examples
  nl1   the same with 1 example

Each worker compiles the cost functions once and reuses them for all its seeds. The
compilation time is reported apart from the optimisation time, as in the paper.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

METHODS = {"cg": (10, 8), "nl64": (1, 64), "nl32": (1, 32), "nl1": (1, 1)}
TIME_STEPS = 100
DT = 2.0
SPECIFICATION_WEIGHT = 2e4


def parse_seeds(text):
    """Turn '0-4,7' into [0, 1, 2, 3, 4, 7]."""
    seeds = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    return seeds


def make_optimizer(problem):
    """Make the authors' optimizer, compiling each cost function only once."""
    try:
        from architect.design.optimization import AdversarialLocalOptimizer
    except ImportError:  # layout of the tag iros22_submission
        from architect.optimization import AdversarialLocalOptimizer

    class CachedOptimizer(AdversarialLocalOptimizer):
        """The compiled functions do not depend on the random key."""

        cache = {}

        def compile_cost_dp(self, prng_key, jit=True):
            if "dp" not in self.cache:
                self.cache["dp"] = super().compile_cost_dp(prng_key, jit)
            return self.cache["dp"]

        def compile_cost_ep(self, prng_key, jit=True):
            if "ep" not in self.cache:
                self.cache["ep"] = super().compile_cost_ep(prng_key, jit)
            return self.cache["ep"]

    return CachedOptimizer(problem)


def work(args):
    """Solve all the (method, seed) pairs that belong to one worker."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from architect.examples.satellite_stl.sat_design_problem import (
        make_sat_design_problem,
    )
    from architect.examples.satellite_stl.sat_stl_specification import (
        make_sat_rendezvous_specification,
    )

    mission_1 = args.mission == 1
    problem = make_sat_design_problem(
        SPECIFICATION_WEIGHT, TIME_STEPS, DT, mission_1=mission_1
    )
    specification = make_sat_rendezvous_specification(mission_1)
    optimizer = make_optimizer(problem)

    jobs = [(s, m) for s in parse_seeds(args.seeds) for m in args.methods.split(",")]
    for seed, method in jobs[args.shard :: args.workers]:
        name = os.path.join(args.out, f"m{args.mission}_{method}_{seed}")
        if os.path.exists(name + ".json"):
            continue
        # Same use of the random key as run_adversarial_local_optimizer.py
        key = jax.random.PRNGKey(seed)
        key, _ = jax.random.split(key)
        key, subkey = jax.random.split(key)
        rounds, n_init = METHODS[method]
        dp, ep, cost, gap, seconds, jit_seconds, last_round, population = (
            optimizer.optimize(
                subkey,
                disp=False,
                rounds=rounds,
                n_init=n_init,
                stopping_tolerance=0.1,
                maxiter=500,
                jit=True,
            )
        )
        trace, effort = problem.simulator(dp, ep)
        times = jnp.linspace(0.0, TIME_STEPS * DT, trace.shape[0])
        signal = jnp.vstack((times.reshape(1, -1), trace.T))
        result = {
            "mission": args.mission,
            "method": method,
            "seed": seed,
            "robustness_authors": float(specification(signal)[1, 0]),
            "cost": float(cost),
            "cost_gap": float(gap),
            "effort": float(effort),
            "opt_time": seconds,
            "jit_time": jit_seconds,
            "rounds": int(last_round) + 1,
            "population": int(population),
        }
        np.savez(name + ".npz", dp=dp, ep=ep, trace=trace)
        with open(name + ".json", "w", encoding="utf-8") as stream:
            json.dump(result, stream)
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", type=int, choices=(1, 2), default=1)
    parser.add_argument("--methods", default="cg,nl64,nl32,nl1")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=-1, help="internal")
    parser.add_argument("--out", default=os.environ.get("OUT_DIR"))
    args = parser.parse_args()
    args.out = args.out or tempfile.mkdtemp(prefix="satellite_")
    os.makedirs(args.out, exist_ok=True)

    if args.shard >= 0:
        work(args)
        return 0

    # One process with one thread for each worker
    environment = dict(
        os.environ,
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    start = time.time()
    children = []
    for shard in range(args.workers):
        command = [sys.executable, os.path.abspath(__file__)]
        command += ["--mission", str(args.mission), "--methods", args.methods]
        command += ["--seeds", args.seeds, "--workers", str(args.workers)]
        command += ["--shard", str(shard), "--out", args.out]
        children.append(subprocess.Popen(command, env=environment))
    codes = [child.wait() for child in children]
    print(f"finished in {time.time() - start:.0f} s, results in {args.out}")
    return max(abs(code) for code in codes)


if __name__ == "__main__":
    sys.exit(main())
