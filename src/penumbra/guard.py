# By Aditeya Natarajan.
"""Sun-avoidance guard: a control barrier function filter with an exact closed-loop projection.

phi is the angle between the camera and the sun, d = phi - (keepout + margin). The barrier is

    H = phi' + kappa(d),   kappa(d) = sqrt(2 a d)  (made linear for d < d0)

H >= 0 says "the satellite can still stop in time". The guard changes the motor command as little
as possible so that H' >= -gamma H.
"""
import math
import numpy as np
from . import quat
from .quat import cross
from .params import DEG, friction

D0 = 0.5 * DEG


def kappa(d, a):
    """Allowed closing speed and its slope at distance d from the boundary."""
    k0 = math.sqrt(2 * a * D0)
    slope0 = a / k0
    if d < D0:
        return k0 + slope0 * (d - D0), slope0
    k = math.sqrt(2 * a * d)
    return k, a / k


def project(u, a, b, lo, hi):
    """argmin |v - u|^2 subject to a.v >= b and lo <= v <= hi.

    The optimality conditions give v = clip(u + lam a) with lam >= 0, and a.v never decreases
    with lam, so bisection on one number solves the problem. Returns (v, feasible).
    """
    v = np.clip(u, lo, hi)
    if a @ v >= b:
        return v, True
    best = np.where(a > 0, hi, lo)
    best = np.where(a == 0, v, best)
    if a @ best < b:
        return best, False
    l0, l1 = 0.0, float(np.max(np.where(a != 0, np.abs(best - u) / np.maximum(np.abs(a), 1e-300), 0)))
    for _ in range(60):
        lam = 0.5 * (l0 + l1)
        if a @ np.clip(u + lam * a, lo, hi) >= b:
            l1 = lam
        else:
            l0 = lam
    return np.clip(u + l1 * a, lo, hi), True


class Guard:
    def __init__(self, p, J=None, cv=None, tc=None):
        self.p = p
        self.J = p.J if J is None else J
        self.Jinv = np.linalg.inv(self.J)
        self.cv = p.cv if cv is None else cv
        self.tc = p.tc if tc is None else tc
        self.healthy = np.ones(4, bool)

    def terms(self, q, w, Om, sun_i):
        """Return phi, phi', and (a, c) such that phi'' = a.u + c for motor torques u."""
        p = self.p
        s, b = quat.rotmat(q).T @ sun_i, p.boresight
        sxb = cross(s, b)
        sn = max(math.sqrt(sxb @ sxb), 1e-6)
        cs = float(s @ b)
        n = sxb / sn
        rate = float(w @ n)
        fr = friction(Om, self.cv, self.tc, p.stribeck)
        h = self.J @ w + p.A @ (p.Jw * Om)
        free = self.Jinv @ (p.A @ fr - cross(w, h))
        sdot = -cross(w, s)
        drift = (float(w @ cross(sdot, b)) - cs * rate * rate) / sn
        return math.atan2(sn, cs), rate, -(p.A.T @ (self.Jinv @ n)), float(n @ free) + drift, fr

    def filter(self, q, w, Om, u, sun_i):
        """Return (safe command, was it changed, barrier value H)."""
        p = self.p
        phi, rate, a, c, fr = self.terms(q, w, Om, sun_i)
        k, slope = kappa(phi - p.keepout - p.margin, p.a_brake)
        H = rate + k
        lo = np.where(self.healthy, -p.u_max, 0.0)
        hi = np.where(self.healthy, p.u_max, 0.0)
        hi = np.where((Om > 0.98 * p.wheel_max) & self.healthy, fr, hi)      # cannot spin up further
        lo = np.where((Om < -0.98 * p.wheel_max) & self.healthy, fr, lo)
        a = a * self.healthy
        v, _ = project(u, a, -p.gamma * H - slope * rate - c, lo, hi)
        return v, bool(np.max(np.abs(v - u)) > 1e-12), H
