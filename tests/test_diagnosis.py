# By Aditeya Natarajan.
import numpy as np
import pytest
from scipy.stats import chi2, norm
from penumbra import detect
from penumbra.params import Params, DEG
from penumbra.sensors import KINDS, Fault, random_fault
from penumbra.sim import Setup, load_friction, random_mission, run

BIG = {"gyro_drift": 5e-4, "gyro_stuck": 0, "tracker_stuck": 0, "tracker_offset": 4 * DEG,
       "wheel_loss": 0.0, "wheel_friction": 10.0}


@pytest.mark.parametrize("k", [3, 20, 60, 300])
def test_wilson_hilferty_against_exact_tail(k):
    x = chi2.ppf([0.05, 0.5, 0.95, 0.999], k)
    assert np.allclose(detect.wh(x, k), norm.ppf([0.05, 0.5, 0.95, 0.999]), atol=0.06)


@pytest.mark.parametrize("kind", list(BIG))
@pytest.mark.parametrize("name", ["chi2", "forest"])
def test_severe_faults_raise_an_alarm(kind, name):
    m = random_mission(Params(), np.random.default_rng(42))
    f = Fault(kind, 75.0, BIG[kind], 1, (0.0, 1.0, 0.0))     # just before the slew at 80 s
    r = run(m, f, Setup(True, detect.load(name)), seed=42, fric=load_friction())
    assert r.alarm_time is not None and 75 <= r.alarm_time < 130


def test_oracle_recovery_restores_pointing():
    for i, kind in enumerate(BIG):
        m = random_mission(Params(), np.random.default_rng(60 + i))
        r = run(m, Fault(kind, 100.0, BIG[kind], 2, (1.0, 0, 0)), Setup(True, "oracle"), seed=i)
        assert r.final_error < 0.5 * DEG, kind
        assert r.min_sun_angle >= Params().keepout, kind


def test_exported_forest_matches_sklearn(tmp_path):
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 14))
    y = np.where(X[:, 0] > 0.3, "none", np.where(X[:, 3] > 0, "gyro_drift", "wheel_loss"))
    model = RandomForestClassifier(15, max_depth=7, random_state=0).fit(X, y)
    detect.Forest.export(model, tmp_path / "f.npz")
    f = detect.Forest(tmp_path / "f.npz")
    P = np.array([f.proba(x) for x in X[:100]])
    assert np.allclose(P, model.predict_proba(X[:100]), atol=1e-6)


def test_random_faults_are_labelled_and_bounded():
    rng = np.random.default_rng(0)
    for kind in KINDS:
        f = random_fault(kind, rng)
        assert f.kind == kind
        assert f.component in ["none", *detect.COMPONENTS]
        assert kind == "none" or 40 <= f.t0 <= 180


def test_simulation_is_deterministic():
    m = random_mission(Params(), np.random.default_rng(5), legs=1)
    a, b = run(m, seed=5), run(m, seed=5)
    assert a.min_sun_angle == b.min_sun_angle and a.final_error == b.final_error


@pytest.mark.parametrize("kind,part", [("gyro_drift", "gyro"), ("tracker_offset", "tracker")])
def test_replay_vote_blames_the_right_sensor_and_restores_filter(kind, part):
    from collections import deque
    from penumbra import quat
    from penumbra.mekf import Mekf
    from penumbra.plant import Plant
    from penumbra.sensors import Sensors
    from penumbra.sim import replay_vote
    p, rng = Params(), np.random.default_rng(4)
    q0 = quat.random(rng)
    s = Plant(p, np.concatenate([q0, [0.01, 0, -0.01], np.zeros(4)]))
    sens = Sensors(p, Fault(kind, 50.0, BIG[kind], 1, (0.0, 1.0, 0.0)), rng)
    f, hist, snaps = Mekf(p, q0), deque(maxlen=200), deque(maxlen=40)
    for k in range(600):
        z = sens.read(k * p.dt, s.y, k % 5 == 0)
        if k % 5 == 0:
            snaps.append((k, f.snapshot()))
        hist.append((k, *z))
        f.step(*z)
        s.step(np.zeros(4))
    before = f.snapshot()
    assert replay_vote(f, snaps, hist) == part
    assert all(np.array_equal(a, b) for a, b in zip(before, f.snapshot()))
    assert f.use_gyro and f.use_tracker
