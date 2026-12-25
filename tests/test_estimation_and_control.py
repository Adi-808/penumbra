# By Aditeya Natarajan.
import numpy as np
import pytest
from scipy.stats import chi2
from penumbra import quat
from penumbra.control import Controller, lqr_gains
from penumbra.mekf import Mekf
from penumbra.params import Params, DEG
from penumbra.sim import Setup, random_mission, run
from penumbra.sysid import identify


@pytest.mark.parametrize("seed", range(6))
def test_nominal_pointing_and_consistency(seed):
    m = random_mission(Params(), np.random.default_rng(seed))
    r = run(m, seed=seed, log=True)
    assert r.final_error < 0.05 * DEG
    # Mean NEES should be near 3; autocorrelated errors make the spread wider than textbook.
    assert 1.5 < r.log["nees"][300:].mean() < 5.5


def test_nees_over_independent_runs():
    """End-of-run errors from separate runs are independent, so a proper chi-square bound applies."""
    v = []
    for s in range(12):
        m = random_mission(Params(), np.random.default_rng(500 + s), legs=1)
        v.append(run(m, seed=500 + s, log=True).log["nees"][-1])
    lo, hi = chi2.ppf([0.001, 0.999], 3 * len(v))
    assert lo < sum(v) < hi


def test_filter_jacobian_by_finite_difference():
    """Covariance growth over one prediction must match a numerically perturbed prediction."""
    p, rng = Params(), np.random.default_rng(3)
    q, w = quat.random(rng), rng.normal(size=3) * 0.04
    t0, t1 = rng.uniform(-200, 200, 4), rng.uniform(-200, 200, 4)
    t1 = t0 + (t1 - t0) * 0.02

    def go(dth, dw):
        f = Mekf(p, quat.mul(q, quat.exp(dth)))
        f.w = w + dw
        f.tach = t0
        f.predict(t1)
        return f
    base, eps, F = go(np.zeros(3), np.zeros(3)), 1e-6, np.zeros((6, 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        g = go(d[:3], d[3:])
        F[:3, i] = quat.small_error(base.q, g.q) / eps
        F[3:, i] = (g.w - base.w) / eps
    f = Mekf(p, q)
    f.w, f.tach, P0 = w, t0, f.P.copy()
    f.predict(t1)
    Fn = np.eye(9)
    Fn[:6, :6] = F
    exact = Fn @ P0 @ Fn.T + f.Q
    sd = np.sqrt(np.diag(exact))
    # The filter keeps first-order terms only, so correlations may differ by about |w| dt = 0.004.
    assert np.max(np.abs((f.P - exact) / np.outer(sd, sd))[:6, :6]) < 0.005
    assert np.allclose(f.P[3:6, 3:6], exact[3:6, 3:6], rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("kind", ["gyro", "tracker"])
def test_filter_survives_losing_either_sensor(kind):
    p, rng = Params(), np.random.default_rng(1)
    from penumbra.plant import Plant
    from penumbra.sensors import Fault, Sensors
    q0 = quat.random(rng)
    s = Plant(p, np.concatenate([q0, [0.01, -0.02, 0.01], rng.uniform(-50, 50, 4)]))
    sens, f = Sensors(p, Fault(), rng), Mekf(p, q0)
    for k in range(900):
        f.step(*sens.read(k * p.dt, s.y, k % p.slow == 0))
        if k == 300:
            setattr(f, f"use_{kind}", False)
        err = quat.angle(f.q, s.y[:4])           # same instant: before the plant moves on
        s.step(np.zeros(4))
    assert err < (0.03 if kind == "gyro" else 0.5) * DEG


def test_lqr_gains_match_closed_form():
    # For angle'' = a the Riccati equation solves by hand.
    q1, q2, r = 1.0, 4.0, 12.0
    k1 = np.sqrt(q1 / r)
    assert np.allclose(lqr_gains(q1, q2, r), [k1, np.sqrt(q2 / r + 2 * k1)])


@pytest.mark.parametrize("lost", [None, 0, 1, 2, 3])
def test_three_wheels_still_give_full_torque_authority(lost):
    p = Params()
    c = Controller(p)
    ok = np.ones(4, bool)
    if lost is not None:
        ok[lost] = False
    c.set_wheels(ok)
    assert np.allclose(p.A @ (c.alloc * ok[:, None]), np.eye(3))
    if lost is not None:
        assert np.allclose(c.alloc[lost], 0, atol=1e-15)


def test_friction_fit_is_unbiased_within_errors():
    p = Params()
    est, se = identify(p, seed=7)
    truth = np.column_stack([p.cv, p.tc])
    assert np.all(np.abs(est - truth) < 4 * se)
    assert np.all(np.abs(est / truth - 1) < 0.05)
