# By Aditeya Natarajan.
"""Closed-loop mission simulation tying every module together."""
from collections import deque
from dataclasses import dataclass, field
import json
import numpy as np
from . import quat
from .control import Controller
from .detect import Window, RESULTS, wh
from .guard import Guard
from .mekf import Mekf
from .params import Params, DEG
from .plant import Plant
from .sensors import Fault, Sensors
from .survival import follow_gain

WARMUP = 20.0          # s before the diagnosers may raise an alarm
PERSIST = 2            # consecutive ticks above threshold
OTHER = {"gyro": "tracker", "tracker": "gyro"}


@dataclass
class Mission:
    q0: np.ndarray
    sun: np.ndarray
    targets: list                      # attitudes, one per leg
    leg: float = 80.0

    @property
    def duration(self):
        return self.leg * len(self.targets)


@dataclass
class Setup:
    """What flies: guard on/off and a diagnoser object, or one of these reference cases:

    'none' never decides, 'oracle' is told the right part 1 s after the fault, and 'mistaken' is
    told to drop the healthy sensor instead (used to measure what a wrong decision costs).
    """
    guard: bool = True
    diagnoser: object = "none"
    hostile: bool = False
    wiggle: object = None              # optional turn from survival.best_wiggle, flown before each leg


@dataclass
class Result:
    min_sun_angle: float               # true camera-sun angle, rad
    final_error: float                 # mean true pointing error in the last 10 s, rad
    alarm_time: float | None = None
    blamed: str | None = None
    guard_fraction: float = 0.0
    features: list = field(default_factory=list)
    log: dict = field(default_factory=dict)
    gains: list = field(default_factory=list)      # (gyro, tracker) response to each wiggle
    wiggles: list = field(default_factory=list)    # the (measured, planned) pairs behind them


def boresight_angle(q, sun, b):
    c = float((quat.rotmat(q) @ b) @ sun)
    return float(np.arccos(np.clip(c, -1, 1)))


def random_mission(p, rng, legs=3):
    """Targets keep 10 degrees clear of the zone, but the straight path between them may not."""
    sun = rng.normal(size=3)
    sun /= np.linalg.norm(sun)
    seq = []
    while len(seq) < legs + 1:
        q = quat.random(rng)
        if boresight_angle(q, sun, p.boresight) < p.keepout + 10 * DEG:
            continue
        if seq and quat.angle(seq[-1], q) > 120 * DEG:
            continue
        seq.append(q)
    return Mission(seq[0], sun, seq[1:])


def load_friction(results=RESULTS):
    d = json.loads((results / "friction.json").read_text())
    return np.array(d["cv"]), np.array(d["tc"])


def run(mission, fault=None, setup=None, seed=0, p=None, collect=False, log=False, fric=None):
    p = p or Params()
    fault, setup = fault or Fault(), setup or Setup()
    rng = np.random.default_rng([seed, 77])
    cv, tc = (p.cv, p.tc) if fric is None else fric
    # The flight software believes a slightly wrong inertia (up to 3 percent per axis).
    J_true = p.J * (1 + np.diag(rng.uniform(-0.03, 0.03, 3)))
    d = rng.normal(size=3)
    Om0 = rng.uniform(-100, 100, 4)
    y0 = np.concatenate([mission.q0, np.zeros(3), Om0])
    plant = Plant(p, y0, J=J_true, disturbance=p.dist * d / np.linalg.norm(d))
    sens = Sensors(p, fault, rng)
    est = Mekf(p, quat.mul(mission.q0, quat.exp(1e-3 * rng.normal(size=3))))
    ctl = Controller(p, detour=setup.guard, hostile=setup.hostile, cv=cv, tc=tc)
    grd = Guard(p, cv=cv, tc=tc)
    win = Window(p, cv, tc)
    diag = setup.diagnoser
    told = diag in ("oracle", "mistaken")
    active = diag != "none" and not told
    watch = getattr(diag, "watch", None)

    steps = int(round(mission.duration / p.dt))
    wig, leg_steps = setup.wiggle, int(round(mission.leg / p.dt))
    u = np.zeros(4)
    history = deque(maxlen=p.rewind * p.slow)
    snaps = deque(maxlen=p.rewind)
    res = Result(np.inf, 0.0)
    hits, guard_on, tail = 0, 0, []
    L = {k: [] for k in ("t", "phi", "err", "est_err", "score", "guard", "u", "wheel", "rate",
                         "nees", "bias")} if log else None
    score = 0.0

    for k in range(steps):
        t = k * p.dt
        slow = k % p.slow == 0
        gyro, tracker, tach = sens.read(t, plant.y, slow)
        if slow:
            snaps.append((k, est.snapshot()))
        history.append((k, gyro, tracker, tach))
        rg, rt = est.step(gyro, tracker, tach)
        ready = win.push(rg, rt, u, tach, slow)

        blame = None
        if told and fault.kind != "none" and res.blamed is None and t >= fault.t0 + 1.0:
            blame = fault.component if diag == "oracle" else OTHER[fault.component]
        elif watch:
            if res.blamed is None:
                blame = watch(t, rg, rt)
        elif slow and ready and t >= WARMUP and res.blamed is None and (active or collect):
            if collect:
                res.features.append((t, win.features(), win.channel_scores()))
            if active:
                score, who = diag.score(win)
                hits = hits + 1 if score > diag.threshold else 0
                if hits >= PERSIST:
                    blame = who
                    if getattr(diag, "replay", False) and not who.startswith("wheel"):
                        blame, evidence = replay_evidence(est, snaps, history)
                        if evidence < diag.evidence:
                            blame = None         # not sure enough yet: keep both, ask again next tick
        if wig and t < mission.duration - mission.leg:
            j = k % leg_steps - leg_steps + len(wig["angle"])
            if j == 0:
                seen = ([], [])
            if j >= 0:
                axis = quat.rotmat(mission.targets[int(t / mission.leg)]).T @ mission.sun
                seen[0].append((gyro @ axis, wig["rate"][j]))
                if tracker is not None:
                    hold = mission.targets[int(t / mission.leg)]
                    seen[1].append((quat.small_error(hold, tracker) @ axis, wig["angle"][j]))
            if j == len(wig["angle"]) - 1:
                gains = [follow_gain(*np.transpose(v)) for v in seen]
                res.gains.append(gains)
                res.wiggles.append(seen)
                if res.blamed is None and (gains[0] < 0.5) != (gains[1] < 0.5):
                    blame = "gyro" if gains[0] < 0.5 else "tracker"
        if blame:
            res.alarm_time, res.blamed = t, blame
            _recover(blame, est, ctl, grd, snaps, history)

        target = mission.targets[min(int(t / mission.leg), len(mission.targets) - 1)]
        aim, spin = target, None
        if wig and t < mission.duration - mission.leg:
            j = k % leg_steps - leg_steps + len(wig["angle"])
            if j >= 0:
                axis = quat.rotmat(target).T @ mission.sun     # turning about the sun line is sun-safe
                aim = quat.mul(target, quat.exp(wig["angle"][j] * axis))
                spin = (wig["rate"][j] + wig["acc"][j] / ctl.kd) * axis
        u = ctl.command(est.q, est.w, tach, aim, mission.sun, spin)
        changed = False
        if setup.guard:
            u, changed, _ = grd.filter(est.q, est.w, tach, u, mission.sun)
            guard_on += changed

        if t >= fault.t0:
            if fault.kind == "wheel_loss":
                plant.eff[fault.index] = fault.size
            elif fault.kind == "wheel_friction":
                plant.drag[fault.index] = fault.size
        phi = boresight_angle(plant.y[:4], mission.sun, p.boresight)
        res.min_sun_angle = min(res.min_sun_angle, phi)
        err = quat.angle(plant.y[:4], target)
        if t >= mission.duration - 10:
            tail.append(err)
        if log:
            dq = quat.small_error(est.q, plant.y[:4])
            for key, v in (("t", t), ("phi", phi), ("err", err), ("est_err", np.linalg.norm(dq)),
                           ("score", score), ("guard", changed), ("u", u.copy()),
                           ("wheel", plant.y[7:].copy()), ("rate", plant.y[4:7].copy()),
                           ("nees", float(dq @ np.linalg.solve(est.P[:3, :3], dq))),
                           ("bias", np.linalg.norm(sens.bias - est.b))):
                L[key].append(v)
        plant.step(u)

    res.final_error = float(np.mean(tail))
    res.guard_fraction = guard_on / steps
    if log:
        res.log = {k: np.array(v) for k, v in L.items()}
    return res


def replay(est, snaps, history, use_gyro, use_tracker):
    """Rewind to the oldest snapshot and rerun the filter with only the chosen sensors."""
    k0, snap = snaps[0]
    est.restore(snap)
    est.use_gyro, est.use_tracker = use_gyro, use_tracker
    return [est.step(g, st, tach) for k, g, st, tach in list(history) if k >= k0]


def replay_evidence(est, snaps, history):
    """Classical isolation: drop each sensor in turn and see which survivor agrees with the wheels.

    If the gyro is broken, a filter without it fits the tracker well, and vice versa. Returns the
    sensor to blame and the log-odds in favour of that choice. A misfit is standard normal if the
    surviving sensor is healthy and is taken as equally likely to be anything if it is not, so the
    log-odds are half the difference of the squared misfits. A negative misfit is a good fit, not
    evidence of a fault, so it counts as zero.
    """
    now = (est.snapshot(), est.use_gyro, est.use_tracker)

    def misfit(drop):
        out = replay(est, snaps, history, drop != "gyro", drop != "tracker")
        r = [a if drop == "tracker" else b for a, b in out]
        r = np.array([v for v in r if v is not None])
        r = r[len(r) // 2:]                          # the most recent half
        return max(wh((r ** 2).sum(), r.size), wh((r.sum(0) ** 2).sum() / len(r), 3))
    scores = {d: misfit(d) for d in ("gyro", "tracker")}
    est.restore(now[0])
    est.use_gyro, est.use_tracker = now[1:]
    a, b = (max(scores[d], 0.0) for d in ("gyro", "tracker"))
    return min(scores, key=scores.get), 0.5 * abs(b * b - a * a)


def replay_vote(est, snaps, history):
    return replay_evidence(est, snaps, history)[0]


def _recover(part, est, ctl, grd, snaps, history):
    """Isolate the blamed part. For sensors, rewind the filter and replay without the bad one."""
    if part.startswith("wheel"):
        healthy = np.ones(4, bool)
        healthy[int(part[-1])] = False
        ctl.set_wheels(healthy)
        grd.healthy = healthy
    else:
        replay(est, snaps, history, part != "gyro", part != "tracker")
