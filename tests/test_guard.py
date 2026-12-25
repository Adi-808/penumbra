# By Aditeya Natarajan.
import numpy as np
import pytest
from scipy.optimize import minimize
from penumbra import quat
from penumbra.guard import D0, Guard, kappa, project
from penumbra.params import Params, DEG
from penumbra.plant import Plant
from penumbra.sim import Setup, random_mission, run


@pytest.mark.parametrize("seed", range(30))
def test_projection_matches_general_optimizer(seed):
    rng = np.random.default_rng(seed)
    u, a = rng.uniform(-1.3, 1.3, 4), rng.normal(size=4)
    b = rng.uniform(-1, 1) * np.abs(a).sum() * 0.9
    lo, hi = -np.ones(4), np.ones(4)
    v, ok = project(u, a, b, lo, hi)
    s = minimize(lambda x: ((x - u) ** 2).sum(), np.clip(u, -1, 1), jac=lambda x: 2 * (x - u),
                 bounds=[(-1, 1)] * 4, constraints={"type": "ineq", "fun": lambda x: a @ x - b,
                                                    "jac": lambda x: a}, options={"ftol": 1e-14})
    assert ok and a @ v >= b - 1e-12
    assert ((v - u) ** 2).sum() <= s.fun + 1e-7
    assert np.allclose(v, s.x, atol=1e-4)


def test_projection_reports_impossible_request():
    v, ok = project(np.zeros(4), np.array([1.0, -1, 0, 0]), 5.0, -np.ones(4), np.ones(4))
    assert not ok and np.allclose(v, [1, -1, 0, 0])


@pytest.mark.parametrize("seed", range(10))
def test_angle_acceleration_formula(seed):
    """phi'' = a.u + c is hand-derived, so check it against differentiating the simulator."""
    p, rng = Params(), np.random.default_rng(seed)
    sun = quat.rotmat(quat.random(rng))[0]
    y = np.concatenate([quat.random(rng), rng.normal(size=3) * 0.05, rng.uniform(-200, 200, 4)])
    u, g = rng.uniform(-1, 1, 4) * p.u_max, Guard(p)
    _, rate, a, c, _ = g.terms(y[:4], y[4:7], y[7:], sun)

    def at(dt):
        s = Plant(p, y)
        s.step(u, dt)
        return g.terms(s.y[:4], s.y[4:7], s.y[7:], sun)[:2]
    e = 1e-3
    (p1, r1), (p0, r0) = at(e), at(-e)
    assert (p1 - p0) / (2 * e) == pytest.approx(rate, abs=1e-6)
    assert (r1 - r0) / (2 * e) == pytest.approx(a @ u + c, abs=1e-5)


def test_kappa_is_smooth_at_the_join():
    lo, hi = kappa(D0 - 1e-12, 0.01), kappa(D0 + 1e-12, 0.01)
    assert np.allclose(lo, hi, rtol=1e-6)


def test_safe_command_is_left_alone():
    p, sun = Params(), np.array([0.0, 0, -1])       # sun directly behind the camera
    u = np.array([1e-4, -2e-4, 3e-4, 0])
    q = quat.exp(np.array([0.3, 0, 0]))
    v, changed, _ = Guard(p).filter(q, np.zeros(3), np.zeros(4), u, sun)
    assert not changed and np.array_equal(u, v)


@pytest.mark.parametrize("seed", range(10))
def test_hostile_controller_cannot_enter_keepout(seed):
    p = Params()
    m = random_mission(p, np.random.default_rng(900 + seed), legs=1)
    assert run(m, setup=Setup(False, hostile=True), seed=seed).min_sun_angle < 5 * DEG
    assert run(m, setup=Setup(True, hostile=True), seed=seed).min_sun_angle >= p.keepout
