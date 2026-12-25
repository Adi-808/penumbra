# By Aditeya Natarajan.
"""Every physical constant and tuning value, in SI units, in one place."""
from dataclasses import dataclass, field
import numpy as np

_S = 1 / np.sqrt(3.0)
DEG = np.pi / 180


@dataclass
class Params:
    # Spacecraft body (small CubeSat-class values)
    J: np.ndarray = field(default_factory=lambda: np.diag([0.12, 0.10, 0.07]))
    # Wheel spin axes: a four-wheel pyramid. Any three columns still span 3-D space.
    A: np.ndarray = field(default_factory=lambda: _S * np.array(
        [[1.0, -1, -1, 1], [1, 1, -1, -1], [1, 1, 1, 1]]))
    Jw: float = 2.0e-5            # wheel spin inertia
    u_max: float = 2.0e-3         # motor torque limit
    wheel_max: float = 628.0      # wheel speed limit (6000 rpm)
    cv: np.ndarray = field(default_factory=lambda: 4e-7 * np.array([1.0, 1.1, 0.9, 1.05]))
    tc: np.ndarray = field(default_factory=lambda: 5e-5 * np.array([1.0, 0.95, 1.1, 0.9]))
    stribeck: float = 5.0         # speed scale of the smoothed Coulomb term
    # Timing
    dt: float = 0.1
    slow: int = 5                 # star tracker and detector run every 5th step (2 Hz)
    # Sensor noise, one sigma
    sig_gyro: float = 1.0e-4      # rad/s per sample
    sig_bias: float = 1.0e-6      # rad/s per step, bias random walk
    sig_st: float = 1.0e-4        # rad per axis (about 20 arcsec)
    sig_tach: float = 0.2         # rad/s
    bias0: float = 2.0e-3         # initial gyro bias
    dist: float = 1.0e-6          # disturbance torque magnitude, N m
    # Controller
    rate_max: float = 3.0 * DEG
    # Sun keep-out
    boresight: np.ndarray = field(default_factory=lambda: np.array([0.0, 0, 1]))
    keepout: float = 30 * DEG
    margin: float = 2 * DEG
    a_brake: float = 0.010        # guaranteed braking acceleration assumed by the guard
    gamma: float = 1.0
    # Detector
    window: int = 20              # slow ticks (10 s)
    rewind: int = 40              # slow ticks of history kept for replay (20 s)


def friction(Om, cv, tc, stribeck):
    return cv * Om + tc * np.tanh(Om / stribeck)
