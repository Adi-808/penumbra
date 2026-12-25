# By Aditeya Natarajan.
"""Checks of the survivability mathematics against exact results and against the full simulation."""
import json
import math
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.stats import chi2, norm
from penumbra import campaign, detect, quat, survival as sv
from penumbra.detect import RESULTS
from penumbra.params import Params, DEG
from penumbra.sensors import Fault
from penumbra.sim import Mission, Setup, load_friction, random_mission, run


def test_simple_drift_solves_its_equation_and_crosses_on_time():
    b, k, m = 0.2, 0.01, 10.0
    sol = solve_ivp(lambda t, y: b - k * y, (0, 100), [0.0], rtol=1e-10, atol=1e-12)
    assert sv.simple_drift(b, k, 100) == pytest.approx(sol.y[0, -1], rel=1e-8)
    assert sv.simple_drift(b, k, sv.simple_time_to_danger(b, k, m)) == pytest.approx(m)
    assert sv.simple_time_to_danger(b, k, b / k) == math.inf          # settles exactly on the edge


def test_evidence_threshold_minimises_expected_cost():
    wrong, wait = 0.35, 6e-4
    need, a = sv.certainty_needed(wrong, wait)
    grid = np.exp(np.linspace(np.log(1e-6), np.log(0.4), 20001))
    assert grid[np.argmin(grid * wrong + wait * np.log(1 / grid))] == pytest.approx(a, rel=2e-3)
    assert need == pytest.approx(math.log((1 - a) / a))
    p = sv.last_chance(3, 1)
    assert (1 - p) * 3 == pytest.approx(p * 1)                        # indifferent at the threshold


def test_mean_filter_covariance_matches_flight_filter():
    p, f = Params(), sv.MeanFilter(Params(), 10.0)
    from penumbra.mekf import Mekf
    m = Mekf(p, np.array([1.0, 0, 0, 0]))
    m.predict(np.zeros(4))                                            # first call only stores the speeds
    for k in range(100):
        m.step(np.zeros(3), np.array([1.0, 0, 0, 0]) if k % 5 == 0 else None, np.zeros(4))
    assert np.allclose(f.P, m.P, rtol=1e-6, atol=1e-18)


def test_drift_is_proportional_to_rate_while_waiting():
    p = Params()
    a, b = (sv.race(p, r, 6.0)["wait"] for r in (1e-5, 1e-4))
    assert b == pytest.approx(10 * a, rel=1e-6)


@pytest.mark.parametrize("policy", ["wait", "right", "wrong"])
def test_predicted_excursion_matches_full_simulation(policy):
    p, q, rate = Params(), np.array([1.0, 0, 0, 0]), 2e-4
    m = Mission(q, np.array([0.0, 1.0, 0.0]), [q], leg=100.0)
    f = Fault("gyro_drift", 60.0, rate, 0)
    d = "none" if policy == "wait" else sv.DriftWatch(p, f, 6.0, "gyro" if policy == "right" else "tracker")
    r = run(m, f, Setup(False, d), seed=3, fric=load_friction(), log=True)
    used = 90 - r.log["phi"][r.log["t"] >= 60].min() / DEG
    want = sv.race(p, rate, 6.0, 40.0)[policy] / DEG
    assert used == pytest.approx(want, rel=0.06, abs=0.03)            # 0.03 deg is ordinary jitter


def test_saved_race_agrees_with_prediction():
    import pandas as pd
    d = pd.read_csv(RESULTS / "race.csv")
    assert (d.violated == d.predicted_violation).mean() > 0.97


def test_wiggle_returns_to_rest_and_is_certified_optimal():
    p = Params()
    w = sv.best_wiggle(p)
    a, dt, n = w["acc"], p.dt, len(w["acc"])
    assert abs(a.sum() * dt) < 1e-12 and abs((n - np.arange(n) - 0.5) @ a * dt * dt) < 1e-12
    assert np.abs(w["angle"]).max() == pytest.approx(0.2 * DEG)
    assert w["energy"].min() == pytest.approx(w["bound"], rel=1e-6)   # equals the bound for every turn
    rng, W, T = np.random.default_rng(0), *sv.motion_matrices(p)
    ends = np.vstack([dt * np.ones(n), dt ** 2 * (n - np.arange(n) - 0.5)])
    for _ in range(50):                                               # no random rival does better
        x = np.convolve(rng.normal(size=n), np.ones(30), "same")
        x -= ends.T @ np.linalg.solve(ends @ ends.T, ends @ x)
        x *= np.linalg.norm(a) / np.linalg.norm(x)
        e = [np.sum((X @ x - np.mean(X @ x)) ** 2) / s ** 2
             for X, s in ((W, p.sig_gyro), (T[::p.slow], p.sig_st))]
        assert min(e) <= w["bound"] * (1 + 1e-9)


def test_wiggle_keeps_the_sun_angle_constant():
    p, rng = Params(), np.random.default_rng(1)
    q, sun = quat.random(rng), np.array([0.0, 0.6, 0.8])
    axis = quat.rotmat(q).T @ sun
    dot = [(quat.rotmat(quat.mul(q, quat.exp(x * axis))) @ p.boresight) @ sun for x in (0, 0.01, 0.3)]
    assert np.ptp(dot) < 1e-12


@pytest.mark.parametrize("kind,part", [("gyro_stuck", "gyro"), ("tracker_stuck", "tracker"), ("none", None)])
def test_wiggle_exposes_a_hidden_fault_before_the_turn(kind, part):
    p = Params()
    m = random_mission(p, np.random.default_rng(42), legs=2)
    r = run(m, Fault(kind, 60.0), Setup(True, "none", wiggle=sv.best_wiggle(p)), seed=1, fric=load_friction())
    assert r.blamed == part
    if part:
        assert r.alarm_time < 80
    else:
        assert np.allclose(r.gains, 1, atol=0.1)


@pytest.mark.parametrize("n,x", [(3, 12.0), (60, 110.0), (60, 200.0), (300, 420.0)])
def test_contour_integral_matches_chi_square(n, x):
    assert sv.weighted_chi2_tail(x, np.ones(n)) == pytest.approx(chi2.sf(x, n), rel=1e-9)


def test_contour_integral_matches_sampling_and_exponential_case():
    lam = np.array([2.0, 2.0, 0.5, 0.5])                              # two exponentials, means 4 and 1
    x = 15.0
    assert sv.weighted_chi2_tail(x, lam) == pytest.approx((4 * math.exp(-x / 4) - math.exp(-x)) / 3, rel=1e-9)
    lam = np.linspace(0.2, 3, 20)
    z = np.random.default_rng(0).normal(size=(200_000, 20)) ** 2 @ lam
    assert sv.weighted_chi2_tail(60, lam) == pytest.approx((z > 60).mean(), rel=0.05)


def test_wilson_hilferty_inverse():
    assert detect.wh(sv.wh_inverse(4.8, 60), 60) == pytest.approx(4.8)


def test_saved_false_alarm_rates_agree_with_theory():
    for c in json.loads((RESULTS / "tails.json").read_text())["check"]:
        assert abs(c["simulated"] - c["exact"]) < 4 * c["se"]


def test_no_evidence_means_no_decision():
    from collections import deque
    from penumbra.mekf import Mekf
    from penumbra.sim import replay_evidence
    p, rng, q = Params(), np.random.default_rng(0), np.array([1.0, 0, 0, 0])
    f, hist, snaps = Mekf(p, q), deque(maxlen=200), deque(maxlen=40)
    for k in range(400):                                              # a healthy satellite at rest
        z = (p.sig_gyro * rng.normal(size=3), quat.exp(p.sig_st * rng.normal(size=3)) if k % 5 == 0 else None,
             p.sig_tach * rng.normal(size=4))
        if k % 5 == 0:
            snaps.append((k, f.snapshot()))
        hist.append((k, *z))
        f.step(*z)
    assert replay_evidence(f, snaps, hist)[1] < detect.load("patient").evidence


@pytest.mark.parametrize("i", [100, 900])
def test_saved_confirmation_rows_reproduce(i):
    import pandas as pd
    row = pd.read_csv(RESULTS / "confirm.csv").iloc[i]
    new = campaign._mc((row.kind, int(row.seed), row.config))
    assert new["min_sun_deg"] == pytest.approx(row.min_sun_deg, abs=0.01) and new["success"] == row.success
