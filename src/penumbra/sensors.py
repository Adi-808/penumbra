# By Aditeya Natarajan.
"""Sensor models and the six injected faults."""
from dataclasses import dataclass
import numpy as np
from . import quat
from .params import DEG

KINDS = ["none", "gyro_drift", "gyro_stuck", "tracker_stuck", "tracker_offset",
         "wheel_loss", "wheel_friction"]


@dataclass
class Fault:
    kind: str = "none"
    t0: float = 1e9
    size: float = 0.0      # drift rate, offset angle, remaining effectiveness or drag factor
    index: int = 0         # wheel number, or gyro axis
    axis: tuple = (1.0, 0.0, 0.0)

    @property
    def component(self):
        if self.kind == "none":
            return "none"
        base = self.kind.split("_")[0]
        return f"wheel{self.index}" if base == "wheel" else base


def random_fault(kind, rng, t_lo=40.0, t_hi=180.0):
    """Draw a fault of the given kind with random time, severity and location."""
    t0 = rng.uniform(t_lo, t_hi)
    index = int(rng.integers(4))
    ax = rng.normal(size=3)
    ax = tuple(ax / np.linalg.norm(ax))
    size = {"none": lambda: 0.0,
            "gyro_drift": lambda: float(np.exp(rng.uniform(np.log(2e-5), np.log(5e-4)))
                                        * rng.choice([-1, 1])),
            "gyro_stuck": lambda: 0.0,
            "tracker_stuck": lambda: 0.0,
            "tracker_offset": lambda: rng.uniform(0.3, 5.0) * DEG,
            "wheel_loss": lambda: rng.uniform(0.0, 0.6),
            "wheel_friction": lambda: rng.uniform(3.0, 10.0)}[kind]()
    if kind == "gyro_drift":
        index %= 3
    return Fault(kind, t0 if kind != "none" else 1e9, size, index, ax)


class Sensors:
    """Stuck sensors keep their electronics noise, so a repeated-value check would not catch them."""

    def __init__(self, p, fault, rng):
        self.p, self.f, self.rng = p, fault, rng
        self.bias = p.bias0 * rng.normal(size=3)
        self.held = None

    def read(self, t, y, want_tracker):
        p, f, n = self.p, self.f, self.rng.normal(size=16)
        on = t >= f.t0
        self.bias = self.bias + p.sig_bias * n[0:3]
        rate, att = y[4:7], y[:4]
        extra = np.zeros(3)
        if on and f.kind in ("gyro_stuck", "tracker_stuck"):
            if self.held is None:
                self.held = (rate.copy(), att.copy())
            if f.kind == "gyro_stuck":
                rate = self.held[0]
            else:
                att = self.held[1]
        if on and f.kind == "gyro_drift":
            extra[f.index] = f.size * (t - f.t0)
        gyro = rate + self.bias + extra + p.sig_gyro * n[3:6]
        tach = y[7:] + p.sig_tach * n[6:10]
        tracker = None
        if want_tracker:
            if on and f.kind == "tracker_offset":
                att = quat.mul(att, quat.exp(f.size * np.array(f.axis)))
            tracker = quat.mul(att, quat.exp(p.sig_st * n[10:13]))
        return gyro, tracker, tach
