"""Short demonstration on mission 1 (about four minutes on two cores).

1. Check the plans stored by the authors with an independent STL monitor.
2. Plan with the counterexample-guided method and with NLopt (1 example) for a few
   seeds, and check the stored trajectories with the same monitor.

PASS: the simulators agree within 1 cm and 1 cm/s; at least 4 of 5 counterexample-guided
plans satisfy the specification for the initial state chosen by the adversary, and no
plan made from a single example does.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

import evaluate
import stl_check

HERE = os.path.dirname(os.path.abspath(__file__))


def check_authors_plans():
    """Print the exact margins of the two plans that are in the repository."""
    corners, inside = stl_check.test_starts()
    centre = (stl_check.LOWER + stl_check.UPPER) / 2
    for mission, folder in evaluate.FOLDERS.items():
        name = os.path.join(evaluate.LOGS, folder, "design_params_opt.csv")
        plan = np.loadtxt(name, delimiter=",").reshape(-1)
        for label, starts in (("centre", centre), ("corners", corners), ("random", inside)):
            margin = stl_check.check_samples(stl_check.simulate(plan, starts)[0])
            values = margin[mission]
            print(
                f"[demo] authors' plan, mission {mission}, {label}: "
                f"{(values > 0).sum()}/{len(values)} satisfied, worst margin "
                f"{values.min():.4f}"
            )


def main():
    check_authors_plans()
    folder = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="satellite_")
    command = [sys.executable, os.path.join(HERE, "run_satellite.py")]
    command += ["--mission", "1", "--methods", "cg,nl1", "--seeds", "0-4"]
    command += ["--workers", "2", "--out", folder]
    subprocess.run(command, check=True)
    table = evaluate.summary(evaluate.evaluate(folder))
    guided, single = table["m1_cg"], table["m1_nl1"]
    passed = (
        guided["ok_own"] >= 4
        and single["ok_own"] == 0
        and max(guided["simulator_error_max"], single["simulator_error_max"]) < 0.01
    )
    print(
        f"[demo] satisfied: guided {guided['ok_own']}/{guided['n']}, "
        f"single example {single['ok_own']}/{single['n']}"
    )
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
