---
venue: IROS
year: 2022
repo: MIT-REALM__architect
url: https://github.com/MIT-REALM/architect
commit: 71eee62
paper: Robust Counterexample-guided Optimization for Planning from Differentiable Temporal Logic
languages: Python (JAX)
ros: none
upstream_docker: none
replication_files: docker/ (Dockerfile, requirements.txt, demo.py, run_satellite.py, stl_check.py, evaluate.py, restart_adversary.py, multistart_planner.py)
base_image: python:3.9-slim-bullseye
gpu_required: "no"
data: bundled (the authors' CSV results for 50 seeds and two of their plans)
demo: satellite rendezvous mission 1, counterexample-guided planner and single-example baseline on 5 seeds, checked with an independent STL monitor
run_command: docker build -f docker/Dockerfile -t architect:demo . && docker run --rm --cpus=2 -e NVIDIA_VISIBLE_DEVICES=void architect:demo
result: success
result_detail: "Specification satisfied against the authors' adversary, own exact check: mission 1 guided 47/50 seeds (paper 47/50), NLopt-64 37/50 (paper 36/50), NLopt-1 0/50 (0/50), NLopt-64 needs 2.0x the time (paper 2.1x); mission 2, 16 of 50 seeds: guided 16/16 (paper 46/50), NLopt-64 13/16 (33/50), 2.3x the time. The Gurobi baseline was not run. Extra: that adversary is a local search; from 8 random starts it breaks 35 of the 50 guided plans of mission 1"
fixes: jaxlib 0.3.0 taken from the JAX wheel index (its CPU wheel is no longer on PyPI); versions pinned to early 2022; own driver for methods and seeds (the authors' script has one method and one mission hard-coded)
image_size: 765 MB
build_minutes: 1
work_minutes: 185
date: "2026-12-28"
---

## Summary

The satellite experiments of the paper run on a CPU with the authors' unchanged planner. The comparison
between the counterexample-guided planner and nonlinear optimisation (NLopt) with random examples was
repeated with the paper's settings: all 50 seeds for mission 1, and seeds 0-15 for mission 2. Every plan
was checked with an independent simulator and an exact (unsmoothed) monitor of the specification.

All criteria fixed before the runs were met. In mission 1 the guided planner satisfies the specification in
47 of 50 seeds, the same count as in the paper, and NLopt with 64 examples in 37 (paper: 36).

Two limits:

- The mixed-integer baseline needs Gurobi and was not run. The Turtlebot demonstration was not run either.
- The "worst case" of the paper comes from a local gradient search. An extra test, below, finds initial
  states that break most of the plans of every method.

## Repository

`MIT-REALM/architect` (the address in the paper) and `dawsonc/architect` (the address in the README) lead to the same
repository, which GitHub now shows as `MIT-REALM/architect_rss_22`. `main` is 71eee62, with 110 commits.
The repository serves several papers:

- `architect/examples/satellite_stl`: the two missions of this paper. `turtle_stl` is its robot demonstration.
- `architect/examples/agv_localization`, `multi_agent_manipulation`: other papers. Not run.
- `architect/design/optimization/adversarial_local_optimizer.py`: Algorithm 1 of the paper.
- `logs/satellite_stl/safety_and_goal_only` (mission 1) and `all_constraints` (mission 2): the authors' results,
  one CSV file for each method and seed. They were committed on 25 and 28 February 2022.

The tag `iros22_submission` (2 March 2022) differs from `main` in the satellite code only by the interpolation in
`stl/signal.py` (`stack` keeps the time samples of the first signal), one removed debugging call, moved modules and
the settings in the run script. `main` (tag `v1.0`) was used.

## Steps

1. **Evaluating the authors' CSV files.** They give exactly the paper's numbers: mission 1 guided 47/50 and 53.7 s,
   NLopt-64 36/50 and 114.3 s; mission 2 guided 46/50 and 194.2 s, NLopt-64 33/50. They are therefore a reference for each seed.
2. **Build.** `jaxlib==0.3.0` is no longer on PyPI for the CPU (`No matching distribution found`). The official
   JAX index still has the wheel, so `docker/requirements.txt` adds `--find-links`. `pymc3`, `arviz` and `torch` were
   left out; the satellite code does not import them.
3. **Driver.** `run_adversarial_local_optimizer.py` has mission 2 and the guided settings hard-coded.
   `docker/run_satellite.py` calls the same functions with the same use of the random key, and only changes `rounds` and
   `n_init`: 10 and 8 for the guided planner, 1 and N for NLopt-N. It compiles the cost once for each worker.
4. **Monitor.** `docker/stl_check.py` has its own dynamics (SciPy matrix exponential, double precision) and exact STL margins.
   It agrees with hand-made cases. Its simulator agrees with the authors' within 0.0001 m and m/s for all plans.
5. **Timing.** Seed 100, which is not scored, was used to measure times and choose the number of seeds.
6. **Criterion**, written before the first scored run and not changed:
   mission 1: guided at least 43/50 (A1), at least 5 more than NLopt-64 (A2), NLopt-1 at most 2/50 (A3), time ratio
   NLopt-64 / guided at least 1.5 (A4), median margin within 0.02 of 0.0562 (A5), median impulse within 25 % of 6939 N s (A6);
   mission 2: guided at least 13/16 (B1), not fewer than NLopt-64 (B2), time ratio at least 1.5 (B3); simulators within 0.01.
7. **Scored runs.** 200 plans for mission 1 (108 min) and 48 for mission 2 (40 min), two processes with one thread each.
8. **Authors' unit tests** for the STL package, the optimisers and the design problems: 24 passed. The tests of
   `design/analysis` were not run (they need `pymc3` and `arviz`).

## Result

Seeds with a satisfied specification, for the initial state chosen by the planner's own adversary:

| | paper (50 seeds) | authors' CSV, same seeds | ours, authors' metric | ours, exact check |
| --- | --- | --- | --- | --- |
| Mission 1, guided | 47/50 | 47/50 | 47/50 | **47/50** |
| Mission 1, NLopt-64 | 36/50 | 36/50 | 39/50 | **37/50** |
| Mission 1, NLopt-32 | Fig. 3 only | 26/50 | 20/50 | **20/50** |
| Mission 1, NLopt-1 | Fig. 3 only | 0/50 | 0/50 | **0/50** |
| Mission 2, guided | 46/50 | 15/16 | 16/16 | **16/16** |
| Mission 2, NLopt-64 | 33/50 | 13/16 | 13/16 | **13/16** |
| Mission 2, NLopt-1 | Fig. 5 only | 0/16 | 0/16 | **0/16** |

Other quantities (ours / authors' CSV for the same seeds):

| | median margin, authors' metric | median impulse (N s) | median cost | mean time (s) |
| --- | --- | --- | --- | --- |
| Mission 1, guided | 0.0561 / 0.0562 | 6561 / 6939 | 0.252 / 0.272 | 62.4 / 53.7 |
| Mission 1, NLopt-64 | 0.0529 / 0.0538 | 8842 / 8517 | 0.394 / 0.378 | 124.3 / 114.3 |
| Mission 1, NLopt-32 | -0.0389 / 0.0100 | 8789 / 9021 | 0.510 / 0.505 | 62.6 / 50.0 |
| Mission 2, guided | 0.0555 / 0.0573 | 6731 / 6923 | 0.261 / 0.270 | 79.4 / 190.2 |
| Mission 2, NLopt-64 | 0.0534 / 0.0553 | 8677 / 8382 | 0.370 / 0.357 | 184.4 / 410.5 |

NLopt-64 takes 2.0 times as long as the guided planner in mission 1 (paper 2.1) and 2.3 times in mission 2 (paper: more
than twice). Compilation is not counted, as in the paper. Times are only indicative, because the host is shared.
The seeds that fail are not the same as the authors' (guided, mission 1: 14, 15, 17; theirs: 4, 14, 16).
A1-A6, B1-B3 and the simulator check: all pass.

Output of the default demo:

```
[demo] authors' plan, mission 1, centre: 1/1 satisfied, worst margin 0.0772
[demo] authors' plan, mission 1, corners: 57/64 satisfied, worst margin -0.4519
[demo] authors' plan, mission 1, random: 999/1000 satisfied, worst margin -0.0117
[demo] authors' plan, mission 2, centre: 1/1 satisfied, worst margin 0.0761
[demo] authors' plan, mission 2, corners: 58/64 satisfied, worst margin -0.7041
[demo] authors' plan, mission 2, random: 1000/1000 satisfied, worst margin 0.0632
finished in 193 s
[demo] satisfied: guided 5/5, single example 0/5
[demo] RESULT: PASS
```

### Extra test: how strong is the adversary? (not scored)

The adversary is a gradient search (L-BFGS-B) that starts at the centre of the set of initial states and, in later rounds
of the guided planner, at its previous answer. So the last attack on a guided plan starts at an example that the plan was
just optimised for. The paper describes this as a local equilibrium. The same plans were tested in three other ways:

| | Mission 1 guided | Mission 1 NLopt-64 | Mission 2 guided | Mission 2 NLopt-64 |
| --- | --- | --- | --- | --- |
| planner's own adversary | 47/50 | 37/50 | 16/16 | 13/16 |
| same search, restarted at the centre | 35/50 | 37/50 | 13/16 | 13/16 |
| same search, all of 8 random starts resisted | 15/50 | 7/50 | 6/16 | 0/16 |
| all 64 corners of the set satisfied | 9/50 | 0/50 | 5/16 | 0/16 |
| 1000 uniform random initial states, mean satisfied | 91.4 % | 97.8 % | 86.5 % | 98.2 % |

The guided planner gives more plans that resist every start or corner. But most of its plans can still be broken by some
initial state inside the set, and for random initial states NLopt-64 does better on average.

## How to reproduce

```bash
# The tested setup. There the Dockerfile is in the root folder; in this branch it is docker/Dockerfile.
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/MIT-REALM__architect.git
cd MIT-REALM__architect
docker build -t architect:demo .
docker run --rm --cpus=2 architect:demo                       # about 4 minutes

# Full comparison (about 2.5 hours). The folder must be writable by user id 1000.
mkdir -p results
RUN="docker run --rm --cpus=2 -v $PWD/results:/out -e OUT_DIR=/out architect:demo python"
$RUN docker/run_satellite.py --mission 1 --seeds 0-49 --workers 2
$RUN docker/run_satellite.py --mission 2 --seeds 0-15 --methods cg,nl64,nl1 --workers 2
$RUN docker/evaluate.py
$RUN docker/restart_adversary.py /out 1 0-49
$RUN docker/restart_adversary.py /out 2 0-15
```

## Limitations / notes

- Mission 2 has 16 seeds instead of 50, and no NLopt-32 (cut for time).
- The mixed-integer baseline was left out (Gurobi licence). No substitute with a free solver was tried. The authors' CSV
  files give 34 of 50 feasible programs in mission 1 and 16 of 50 in mission 2, none satisfied under the adversary.
- For mission 1, `run_milp_mission_1.py` calls the guided optimiser (`rounds=10, n_init=8`) on the mixed-integer plan before it
  computes "STL Robustness", so that value belongs to a re-optimised plan. The plan as solved is under "Pre-adversary STL
  Robustness" (-74.3 for seed 0, against -2.87 after). This favours the baseline and does not change the paper's conclusion.
- The authors' "STL Robustness" uses a smoothed maximum (`smoothing=100`). The exact margin differs by about 0.02 in the
  median, and changes the sign for 2 of the 248 plans (mission 1, NLopt-64, seeds 4 and 12).
- The paper writes the cost as J = rho + lambda I; the code minimises -rho + lambda I, which is what the text describes.
- Paper and code use 353 km, which is an altitude, as the semi-major axis of the orbit. This gives a mean motion about 83
  times higher than in a real orbit at that altitude. It is the same for all methods, and was kept.
- The Turtlebot demonstration needs the robot. The AGV and manipulation examples belong to other papers.
- Containers ran with `--cpus=2 --memory=24g`, without GPU.

## Reviewer note (2026-12-28)

- All 248 saved plans were simulated again with separate code (Runge-Kutta integration, own check of the specification): the same counts in all seven groups (mission 1: 47, 37, 20 and 0 of 50; mission 2: 16, 13 and 0 of 16),
  states within 0.0001 of the saved ones, the same median impulse. The criterion file is older than the first scored plan.
- `success` covers the guided planner against NLopt, complete for mission 1 and with 16 of the 50 seeds for mission 2. It does not cover the mixed-integer baseline or the robot demonstration.
- The extra test of the adversary is outside the criterion. It does not contradict the paper, which speaks of a local equilibrium.

## Test of this branch (2026-12-28)

This branch has the same files, with two differences: the Dockerfile is in `docker/`, because the repository serves
several papers, and there is one more script, `docker/multistart_planner.py`, for the test below.
`restart_adversary.py` has a new optional argument (the methods).

**Fresh clone, build and default demo:** built without cache in 2 minutes, 765 MB. The demo ends with PASS: guided 5/5 seeds, single
example 0/5, and the same margins of the authors' plans as above. From the same image, `multistart_planner.py`, `evaluate.py`
and `restart_adversary.py` were run for seed 0. `pytest docker` collects the new files without errors (they contain no tests).
The long runs above were not repeated.

**A planner whose adversary uses several starts** (exploratory, no criterion; the settings and the seeds were written down
before the first run). In each round the authors' search runs from the last counterexample and from 8 random initial states,
and the worst answer joins the examples. The cost functions, the first 8 examples and the optimiser settings are the authors'.
It stops when the worst answer is within 0.1 of an example that is already there. Mission 1, seeds 0-9, all runs reported:

| | guided planner, as released | NLopt-64 | guided, 9 starts for the adversary |
| --- | --- | --- | --- |
| search restarted at the centre | 8/10 | 5/10 | 10/10 |
| all of 8 random starts resisted | 2/10 | 0/10 | 10/10 |
| all 64 corners satisfied | 1/10 | 0/10 | 8/10 |
| 1000 uniform random initial states, mean satisfied | 88.6 % | 98.6 % | 99.95 % |
| median examples at the end | 10 | 64 | 15 |
| median impulse (N s) | 6132 | 8861 | 6396 |
| mean optimisation time (s) | 78 | 152 | 91 |

The 8 random starts of the check are not the ones that the planner used. The times come from different runs on a shared
computer, so they are only indicative. Mission 2 and the other 40 seeds were not run with this variant.

```bash
RUN="docker run --rm --cpus=2 -v $PWD/multistart:/out -e OUT_DIR=/out architect:demo python"
$RUN docker/multistart_planner.py /out 1 0-9              # about 20 minutes with one process
$RUN docker/evaluate.py
$RUN docker/restart_adversary.py /out 1 0-9 8 cg
```

**Orbit.** With mu = 3.986e14 m^3/s^2, a = 353 km gives n = 0.0952 rad/s, a period of 66 s. An orbit at an altitude of
353 km (a = 6724 km) has n = 0.00114 rad/s, a period of 91.5 min. The ratio is 83.
