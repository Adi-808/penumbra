# By Aditeya Natarajan.
"""Pointing controller: LQR gains, slew-rate limit, sun detour and wheel allocation."""
import math
import numpy as np
from scipy.linalg import solve_continuous_are
from . import quat
from .quat import cross
from .params import DEG, friction


def lqr_gains(q_angle=1.0, q_rate=4.0, r=12.0):
    """Optimal gains for one axis modelled as a double integrator, angle'' = a."""
    A = np.array([[0.0, 1], [0, 0]])
    B = np.array([[0.0], [1]])
    P = solve_continuous_are(A, B, np.diag([q_angle, q_rate]), np.array([[r]]))
    return (B.T @ P / r).ravel()


class Controller:
    def __init__(self, p, J=None, detour=True, hostile=False, cv=None, tc=None):
        self.p = p
        self.J = p.J if J is None else J
        k = lqr_gains()
        self.kp, self.kd = k[0] / k[1], k[1]     # outer angle loop, inner rate loop
        self.detour, self.hostile = detour, hostile
        self.cv = p.cv if cv is None else cv
        self.tc = p.tc if tc is None else tc
        self.set_wheels(np.ones(4, bool))

    def set_wheels(self, healthy):
        self.healthy = healthy
        self.alloc = np.linalg.pinv(self.p.A * healthy)

    def command(self, q, w, Om, q_target, sun_i, spin=None):
        p = self.p
        R = quat.rotmat(q)
        s, b = R.T @ sun_i, p.boresight
        sxb = cross(s, b)
        sn = math.sqrt(sxb @ sxb)
        phi = math.atan2(sn, float(s @ b))
        n = sxb / max(sn, 1e-9)                 # rotating about +n moves the camera off the sun
        if self.hostile:
            wd = -p.rate_max * n                # an adversary that steers straight at the sun
        else:
            wd = self.kp * quat.small_error(q, q_target)
            if spin is not None:
                wd = wd + spin                  # planned rate of the diagnostic wiggle
            m = math.sqrt(wd @ wd)
            if m > p.rate_max:
                wd *= p.rate_max / m
            inward = float(wd @ n)
            if self.detour and inward < 0 and phi < p.keepout + p.margin + 8 * DEG:
                bt = R.T @ (quat.rotmat(q_target) @ b)     # target boresight in body axes
                side = 1.0 if float(cross(b, bt) @ s) >= 0 else -1.0
                wd = wd - inward * n + side * 0.6 * p.rate_max * s
        h = self.J @ w + p.A @ (p.Jw * Om)
        torque = self.J @ (self.kd * (wd - w)) + cross(w, h)
        u = -self.alloc @ torque
        u += friction(Om, self.cv, self.tc, p.stribeck)
        u = u * self.healthy
        m = np.max(np.abs(u)) / p.u_max
        return u / m if m > 1 else u
