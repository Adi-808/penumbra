# By Aditeya Natarajan.
"""Data generation, training, calibration, Monte Carlo and worst-case search.

Seeds for training, calibration and testing come from disjoint ranges.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from . import detect, quat, survival
from .detect import RESULTS, FEATURES, COMPONENTS
from .mekf import Mekf
from .params import Params, DEG
from .sensors import KINDS, Fault, random_fault
from .sim import Mission, Setup, load_friction, random_mission, run, PERSIST
from .sysid import identify

TRAIN, CALIB, TEST, DEV, CONFIRM = 0, 100_000, 200_000, 300_000, 400_000
FALSE_ALARM_TARGET = 0.02           # per four-minute mission
CONFIGS = ["unprotected", "guard only", "guard + chi2", "guard + replay",
           "guard + patient", "guard + forest", "guard + oracle"]
SENSOR_KINDS = ["gyro_drift", "gyro_stuck", "tracker_stuck", "tracker_offset"]
WORKERS = max(1, (os.cpu_count() or 2) - 2)


def pmap(fn, items):
    with ProcessPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, items, chunksize=4))


def scenario(kind, seed):
    rng = np.random.default_rng(seed)
    return random_mission(Params(), rng), random_fault(kind, rng)


# ---------------------------------------------------------------- stage 1: friction
def stage_friction():
    p = Params()
    est, se = identify(p)
    d = {"cv": est[:, 0].tolist(), "tc": est[:, 1].tolist(), "cv_se": se[:, 0].tolist(),
         "tc_se": se[:, 1].tolist(), "cv_true": p.cv.tolist(), "tc_true": p.tc.tolist()}
    (RESULTS / "friction.json").write_text(json.dumps(d, indent=1))


# ---------------------------------------------------------------- stage 2: data, train, calibrate
def _collect(job):
    kind, seed = job
    m, f = scenario(kind, seed)
    r = run(m, f, Setup(guard=True), seed=seed, collect=True, fric=load_friction())
    return (kind, seed, f.t0, np.array([x[0] for x in r.features]),
            np.array([x[1] for x in r.features]), np.array([x[2] for x in r.features]))


def stage_train(n_fault=120, n_none=180):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupShuffleSplit
    jobs = [(k, TRAIN + i * 1000 + j) for i, k in enumerate(KINDS)
            for j in range(n_none if k == "none" else n_fault)]
    X, y, g = [], [], []
    for kind, seed, t0, t, F, _ in pmap(_collect, jobs):
        # Skip the first 2 s after onset, where the window is still almost all healthy data.
        keep = ((t < t0) | (t > t0 + 2)) & (np.arange(len(t)) % 4 == 0)
        X.append(F[keep])
        y += [kind if tt >= t0 else "none" for tt in t[keep]]
        g += [seed] * int(keep.sum())
    X, y, g = np.vstack(X), np.array(y), np.array(g)

    def make():
        return RandomForestClassifier(100, max_depth=12, min_samples_leaf=5, n_jobs=WORKERS,
                                      class_weight="balanced_subsample", random_state=0)
    a, b = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(X, y, g))
    acc = float((make().fit(X[a], y[a]).predict(X[b]) == y[b]).mean())
    model = make().fit(X, y)
    detect.Forest.export(model, RESULTS / "forest.npz")
    info = {"windows": len(y), "runs": len(jobs), "held_out_window_accuracy": acc,
            "importance": dict(zip(FEATURES, model.feature_importances_.tolist())),
            "sklearn_check": float(np.abs(detect.Forest(RESULTS / "forest.npz").proba(X[7])
                                          - model.predict_proba(X[7:8])[0]).max())}
    (RESULTS / "training.json").write_text(json.dumps(info, indent=1))


def _nominal_peak(seed):
    """Largest score that would have persisted long enough to raise an alarm, for both methods."""
    _, _, _, t, F, C = _collect(("none", seed))
    forest = detect.Forest(RESULTS / "forest.npz")
    out = []
    for s in (C.max(1), np.array([1 - dict(zip(forest.classes, forest.proba(f)))["none"] for f in F])):
        out.append(float(np.max(np.min([s[i:len(s) - PERSIST + 1 + i] for i in range(PERSIST)], axis=0))))
    return out


def stage_calibrate(n=300):
    peaks = np.array(pmap(_nominal_peak, range(CALIB, CALIB + n)))
    th = np.quantile(peaks, 1 - FALSE_ALARM_TARGET, axis=0)
    (RESULTS / "thresholds.json").write_text(json.dumps(
        {"chi2": float(th[0]), "forest": float(th[1]), "target": FALSE_ALARM_TARGET, "runs": n}, indent=1))


# ---------------------------------------------------------------- stage 3: how sure to be
def stage_costs(n=60):
    """Measure what waiting and what a wrong decision cost, then set the evidence needed to act."""
    jobs = [(k, DEV + i * 1000 + j, c) for i, k in enumerate(SENSOR_KINDS) for j in range(n)
            for c in ("guard only", "guard + mistaken")]
    d = pd.DataFrame(pmap(_mc, jobs))
    rate = d.pivot_table(index="kind", columns="config", values="sun_violation")
    wait, wrong = float(rate["guard only"].mean()), float(rate["guard + mistaken"].mean())
    p = Params()
    checks = float((240.0 - d.t0).mean() / (p.slow * p.dt))
    need, a = survival.certainty_needed(wrong, wait / checks)
    (RESULTS / "decision.json").write_text(json.dumps(
        {"runs": len(d), "violation": rate.to_dict(), "wait": wait, "wrong": wrong, "checks": checks,
         "error_probability": a, "evidence": need,
         "last_chance": survival.last_chance(wrong, wait)}, indent=1))


# ---------------------------------------------------------------- stage 4: paired Monte Carlo
def setup_for(name):
    return Setup(guard=name != "unprotected",
                 diagnoser={"guard + chi2": lambda: detect.load("chi2"),
                            "guard + replay": lambda: detect.load("replay"),
                            "guard + patient": lambda: detect.load("patient"),
                            "guard + mistaken": lambda: "mistaken",
                            "guard + forest": lambda: detect.load("forest"),
                            "guard + oracle": lambda: "oracle"}.get(name, lambda: "none")())


def _mc(job):
    kind, seed, cfg = job
    m, f = scenario(kind, seed)
    r = run(m, f, setup_for(cfg), seed=seed, fric=load_friction())
    early = r.alarm_time is not None and r.alarm_time < f.t0
    return dict(kind=kind, seed=seed, config=cfg, t0=f.t0, size=f.size, component=f.component,
                min_sun_deg=r.min_sun_angle / DEG, final_deg=r.final_error / DEG,
                alarm=r.alarm_time, blamed=r.blamed or "", false_alarm=early,
                delay=None if r.alarm_time is None or early else r.alarm_time - f.t0,
                correct=(r.blamed == f.component) and not early, guard_fraction=r.guard_fraction,
                sun_violation=r.min_sun_angle < Params().keepout,
                success=(r.min_sun_angle >= Params().keepout) and r.final_error < 0.5 * DEG)


def _campaign(base, configs, n_fault, n_none):
    return pd.DataFrame(pmap(_mc, [(k, base + i * 1000 + j, c) for i, k in enumerate(KINDS)
                                   for j in range(n_none if k == "none" else n_fault) for c in configs]))


def stage_montecarlo(n_fault=60, n_none=200):
    _campaign(TEST, CONFIGS, n_fault, n_none).to_csv(RESULTS / "montecarlo.csv", index=False)


def stage_confirm(n_fault=60, n_none=200):
    """The patient rule was designed after the test results were known, so check it on new missions."""
    _campaign(CONFIRM, ["guard + replay", "guard + patient", "guard + forest"], n_fault, n_none).to_csv(
        RESULTS / "confirm.csv", index=False)


# ---------------------------------------------------------------- stage 5: predictions against simulation
HOLD, HORIZON = 60.0, 120.0


def _race(job):
    """A gyro drift pushes a satellite that is holding `margin` degrees outside the keep-out zone."""
    seed, policy = job
    p, rng = Params(), np.random.default_rng(DEV + 50_000 + seed)
    rate = float(np.exp(rng.uniform(np.log(2e-5), np.log(5e-3))))
    margin = float(np.exp(rng.uniform(np.log(0.03), np.log(100))))
    need = json.loads((RESULTS / "decision.json").read_text())["evidence"]
    q = np.array([1.0, 0, 0, 0])
    a = p.keepout + margin * DEG                        # a drift about +x turns the camera to the sun
    m = Mission(q, np.array([0.0, np.sin(a), np.cos(a)]), [q], leg=HOLD + HORIZON)
    f = Fault("gyro_drift", HOLD, rate, 0)
    d = "none" if policy == "wait" else survival.DriftWatch(p, f, need, "gyro" if policy == "right" else "tracker")
    r = run(m, f, Setup(False, d), seed=seed, fric=load_friction(), log=True)
    used = float(a - r.log["phi"][r.log["t"] >= HOLD].min())     # from the fault onwards
    pred = survival.race(p, rate, need, HORIZON)
    return dict(seed=seed, policy=policy, rate=rate, margin_deg=margin, violated=used > margin * DEG,
                excursion_deg=used / DEG, predicted_deg=pred[policy] / DEG,
                predicted_violation=pred[policy] / DEG > margin, predicted_sure=pred["sure"],
                sure=None if r.alarm_time is None else r.alarm_time - HOLD)


def stage_race(n=150):
    pd.DataFrame(pmap(_race, [(s, c) for s in range(n) for c in ("wait", "right", "wrong")])).to_csv(
        RESULTS / "race.csv", index=False)


def _wiggle(job):
    """A sensor sticks while the satellite holds still. Is it caught before the next turn?"""
    kind, seed, use, base = job
    p = Params()
    m, f = scenario(kind, base + 60_000 + seed)
    rng = np.random.default_rng([seed, 5])
    if kind != "none":
        f.t0 = float(rng.uniform(50, 68) + 80 * rng.integers(2))
    w = survival.best_wiggle(p)
    r = run(m, f, Setup(True, detect.load("patient"), wiggle=w if use else None),
            seed=seed, fric=load_friction())
    turn = 80.0 if f.t0 < 80 else 160.0
    return dict(kind=kind, seed=seed, wiggle=use, t0=f.t0, alarm=r.alarm_time, blamed=r.blamed or "",
                correct=r.blamed == f.component, before_turn=r.blamed == f.component and r.alarm_time < turn,
                min_sun_deg=r.min_sun_angle / DEG, final_deg=r.final_error / DEG,
                sun_violation=r.min_sun_angle < p.keepout,
                success=r.min_sun_angle >= p.keepout and r.final_error < 0.5 * DEG)


def stage_wiggle(n=100, base=CONFIRM):
    jobs = [(k, 1000 * i + j, u, base) for i, k in enumerate(("gyro_stuck", "tracker_stuck", "none"))
            for j in range(n) for u in (False, True)]
    pd.DataFrame(pmap(_wiggle, jobs)).to_csv(RESULTS / "wiggle.csv", index=False)


def _tail(job):
    """Fraction of fault-free checks above a score when the sensors are noisier than assumed."""
    noise, seed, score = job
    p = Params()
    rng, est = np.random.default_rng([seed, 9]), Mekf(p, np.array([1.0, 0, 0, 0]))
    rows, bias = [], np.zeros(3)
    for k in range(9000):
        bias = bias + p.sig_bias * rng.normal(size=3)
        g = bias + noise * p.sig_gyro * rng.normal(size=3)
        st = quat.exp(noise * p.sig_st * rng.normal(size=3)) if k % p.slow == 0 else None
        _, rt = est.step(g, st, p.sig_tach * rng.normal(size=4))
        if rt is not None:
            rows.append(rt @ rt)
    d = np.convolve(rows, np.ones(p.window), "valid")[200:]
    return noise, seed, float((d > survival.wh_inverse(score, 3 * p.window)).mean())


def stage_tails(runs=60, score=2.5):
    p = Params()
    th = json.loads((RESULTS / "thresholds.json").read_text())["chi2"]
    d = pd.DataFrame(pmap(_tail, [(c, s, score) for c in (1.0, 1.05, 1.1) for s in range(runs)]),
                     columns=["noise", "seed", "rate"])
    g = d.groupby("noise").rate
    out = {"score": score, "threshold": th, "runs": runs,
           "check": [dict(noise=c, simulated=float(v), se=float(e),
                          exact=survival.false_alarm_probability(p, score, c))
                     for c, v, e in zip(g.mean().index, g.mean(), g.sem())],
           "at_threshold": [dict(noise=float(c), tracker=survival.false_alarm_probability(p, th, c),
                                 gyro=survival.false_alarm_probability(p, th, c, "gyro"))
                            for c in np.linspace(1, 1.15, 7)]}
    (RESULTS / "tails.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- stage 6: worst-case search
def pointing(polar, azimuth, roll):
    """Attitude whose +z axis sits `polar` radians from an inertial +z sun."""
    q = quat.mul(quat.exp(np.array([0, 0, azimuth])), quat.exp(np.array([0, polar, 0])))
    return quat.mul(q, quat.exp(np.array([0, 0, roll])))


SEARCHES = {"no fault, hostile controller": ("none", True, "none"),
            "tracker offset, hostile, forest": ("tracker_offset", True, "forest"),
            "gyro stuck, replay": ("gyro_stuck", False, "replay"),
            "gyro stuck, forest": ("gyro_stuck", False, "forest"),
            "gyro stuck, patient": ("gyro_stuck", False, "patient")}


def decode(x, kind):
    """Eleven numbers in [0,1] describe one two-leg mission and its fault."""
    lo, hi = 40 * DEG, 150 * DEG
    q = [pointing(lo + (hi - lo) * x[3 * i], 2 * np.pi * x[3 * i + 1], 2 * np.pi * x[3 * i + 2])
         for i in range(3)]
    m = Mission(q[0], np.array([0.0, 0, 1]), q[1:], leg=70.0)
    a, z = 2 * np.pi * x[9], 0.0
    size = (0.3 + 4.7 * x[10]) * DEG
    f = Fault(kind, 40 + 60 * x[11], size, 0, (np.cos(a), np.sin(a), z)) if kind != "none" else Fault()
    return m, f


def _search(name):
    from scipy.optimize import differential_evolution
    kind, hostile, diag = SEARCHES[name]
    d = "none" if diag == "none" else detect.load(diag)
    fric, seen = load_friction(), []

    def cost(x):
        m, f = decode(x, kind)
        r = run(m, f, Setup(True, d, hostile), seed=5, fric=fric)
        seen.append(r.min_sun_angle / DEG)
        return seen[-1]
    out = differential_evolution(cost, [(0, 1)] * 12, popsize=3, maxiter=7, polish=False, seed=3)
    return name, dict(worst_deg=float(out.fun), evaluations=len(seen),
                      violations=int(np.sum(np.array(seen) < 30)), x=out.x.tolist(),
                      running_min=np.minimum.accumulate(seen).tolist())


def stage_search():
    with ProcessPoolExecutor(min(WORKERS, len(SEARCHES))) as ex:
        (RESULTS / "search.json").write_text(json.dumps(dict(ex.map(_search, SEARCHES)), indent=1))


STAGES = {"friction": stage_friction, "train": stage_train, "calibrate": stage_calibrate,
          "costs": stage_costs, "montecarlo": stage_montecarlo, "confirm": stage_confirm,
          "race": stage_race, "wiggle": stage_wiggle, "tails": stage_tails, "search": stage_search}
