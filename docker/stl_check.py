"""Independent check of the two mission specifications (NumPy only, no smoothing).

Nothing here uses the authors' package. Quantitative semantics of STL:

  reach   = max_t (0.1 - r(t))
  speed   = max_t min( min_{s>=t} (0.1 - v(s)), min_{s<=t} (r(s) - 2) )
  loiter  = max_t min_{t<=s<=t+10} min( r(s) - 2, 3 - r(s) )

Mission 1 is min(reach, speed); mission 2 is min(reach, speed, loiter).
"""
import numpy as np
from scipy.linalg import expm

DT = 2.0
SUBSTEPS = 20
MASS = 500.0
MEAN_MOTION = np.sqrt(3.986e14 / 353e3**3)  # value of a used by paper and code
LOWER = np.array([10.0, 10.0, -3.0, -1.0, -1.0, -1.0])
UPPER = np.array([13.0, 13.0, 3.0, 1.0, 1.0, 1.0])


def discrete_dynamics(step):
    """Exact zero-order-hold matrices of the Clohessy-Wiltshire-Hill equations."""
    n = MEAN_MOTION
    m = np.zeros((9, 9))
    m[0:3, 3:6] = np.eye(3)
    m[3, 0], m[3, 4] = 3 * n**2, 2 * n
    m[4, 3] = -2 * n
    m[5, 2] = -(n**2)
    m[3:6, 6:9] = np.eye(3) / MASS
    f = expm(step * m)
    return f[:6, :6], f[:6, 6:]


def simulate(design, starts):
    """Closed-loop simulation of a plan from several initial states.

    Returns the states at the steps, (batch, steps + 1, 6), the states every
    DT / SUBSTEPS, (batch, steps * SUBSTEPS + 1, 6), and the impulse, (batch,).
    """
    design = np.asarray(design, dtype=float)
    gain = design[:18].reshape(3, 6)
    plan = design[18:].reshape(-1, 9)
    a, b = discrete_dynamics(DT / SUBSTEPS)
    x = np.atleast_2d(np.asarray(starts, dtype=float))
    fine = [x]
    effort = np.zeros(len(x))
    for row in plan:
        u = row[:3] - (x - row[3:]) @ gain.T
        effort += DT * np.abs(u).sum(axis=1)
        for _ in range(SUBSTEPS):
            x = x @ a.T + u @ b.T
            fine.append(x)
    fine = np.stack(fine, axis=1)
    return fine[:, ::SUBSTEPS], fine, effort


def densify(values):
    """Linear interpolation between the samples of (batch, time)."""
    weights = np.arange(SUBSTEPS) / SUBSTEPS
    inner = values[:, :-1, None] * (1 - weights) + values[:, 1:, None] * weights
    return np.concatenate((inner.reshape(len(values), -1), values[:, -1:]), axis=1)


def robustness(radius, speed, step):
    """Exact margins of (batch, time) signals sampled every `step` seconds."""
    reach = (0.1 - radius).max(axis=1)
    slow_from_here = np.minimum.accumulate((0.1 - speed)[:, ::-1], axis=1)[:, ::-1]
    outside_so_far = np.minimum.accumulate(radius - 2.0, axis=1)
    limit = np.minimum(slow_from_here, outside_so_far).max(axis=1)
    ring = np.minimum(radius - 2.0, 3.0 - radius)
    width = int(round(10.0 / step)) + 1
    windows = np.lib.stride_tricks.sliding_window_view(ring, width, axis=1)
    loiter = windows.min(axis=2).max(axis=1)
    mission_1 = np.minimum(reach, limit)
    return {
        "reach": reach,
        "speed": limit,
        "loiter": loiter,
        1: mission_1,
        2: np.minimum(mission_1, loiter),
    }


def check_samples(states):
    """Margins of sampled states; predicates are linear between the samples."""
    radius = np.linalg.norm(states[..., :3], axis=-1)
    speed = np.linalg.norm(states[..., 3:], axis=-1)
    return robustness(densify(radius), densify(speed), DT / SUBSTEPS)


def check_continuous(fine):
    """Margins of the continuous motion between the control updates."""
    radius = np.linalg.norm(fine[..., :3], axis=-1)
    speed = np.linalg.norm(fine[..., 3:], axis=-1)
    return robustness(radius, speed, DT / SUBSTEPS)


def test_starts(count=1000):
    """The 64 corners of the set of initial states, then random points of it."""
    corners = np.array(np.meshgrid(*zip(LOWER, UPPER), indexing="ij")).reshape(6, -1).T
    inside = np.random.default_rng(2022).uniform(LOWER, UPPER, size=(count, 6))
    return corners, inside
