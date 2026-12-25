# By Aditeya Natarajan.
"""Nine-state multiplicative extended Kalman filter: attitude error, body rate, gyro bias.

The rate is predicted from conservation of angular momentum using *measured* wheel speeds. That
gives a third, independent source of rate information, so the filter keeps working with either the
gyro or the star tracker switched off, and a weak wheel does not corrupt the prediction.
"""
import numpy as np
from . import quat
from .quat import skew, cross

I3, I9 = np.eye(3), np.eye(9)


class Mekf:
    def __init__(self, p, q0, J=None):
        self.p = p
        self.J = p.J if J is None else J
        self.Jinv = np.linalg.inv(self.J)
        self.JA = p.Jw * self.Jinv @ p.A
        self.q = np.array(q0, float)
        self.w = np.zeros(3)
        self.b = np.zeros(3)
        self.P = np.diag([1e-6] * 3 + [1e-4] * 3 + [p.bias0 ** 2] * 3)
        self.tach = None
        self.use_gyro = True
        self.use_tracker = True
        sr = 2 * p.sig_tach ** 2 * self.JA @ self.JA.T
        self.Q = np.zeros((9, 9))
        self.Q[0:3, 0:3] = 1e-12 * I3
        self.Q[3:6, 3:6] = sr + 1e-12 * I3
        self.Q[6:9, 6:9] = p.sig_bias ** 2 * I3

    def snapshot(self):
        return (self.q.copy(), self.w.copy(), self.b.copy(), self.P.copy(),
                None if self.tach is None else self.tach.copy())

    def restore(self, s):
        self.q, self.w, self.b, self.P = (a.copy() for a in s[:4])
        self.tach = None if s[4] is None else s[4].copy()

    def predict(self, tach):
        p, dt = self.p, self.p.dt
        if self.tach is None:
            self.tach = tach
            return
        w0 = self.w
        h = self.J @ w0 + p.A @ (p.Jw * self.tach)
        w1 = w0 - self.JA @ (tach - self.tach) - dt * self.Jinv @ cross(w0, h)
        wm = 0.5 * (w0 + w1)
        self.q = quat.normalize(quat.mul(self.q, quat.exp(wm * dt)))
        F = I9.copy()
        F[0:3, 0:3] -= dt * skew(wm)
        F[0:3, 3:6] = dt * I3
        F[3:6, 3:6] -= dt * self.Jinv @ (skew(w0) @ self.J - skew(h))
        self.P = F @ self.P @ F.T + self.Q
        self.w, self.tach = w1, tach

    def _update(self, H, r, var):
        S = H @ self.P @ H.T + var * I3
        K = np.linalg.solve(S, H @ self.P).T
        d = K @ r
        self.q = quat.normalize(quat.mul(self.q, quat.exp(d[0:3])))
        self.w = self.w + d[3:6]
        self.b = self.b + d[6:9]
        M = I9 - K @ H
        self.P = M @ self.P @ M.T + var * K @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return np.linalg.solve(np.linalg.cholesky(S), r)     # whitened innovation

    H_GYRO = np.hstack([np.zeros((3, 3)), I3, I3])
    H_ST = np.hstack([I3, np.zeros((3, 6))])

    def step(self, gyro, tracker, tach):
        """Advance one sample. Returns whitened gyro and tracker innovations (None if unused)."""
        self.predict(tach)
        rg = rt = None
        if self.use_gyro:
            rg = self._update(self.H_GYRO, gyro - self.w - self.b, self.p.sig_gyro ** 2)
        if self.use_tracker and tracker is not None:
            rt = self._update(self.H_ST, quat.small_error(self.q, tracker), self.p.sig_st ** 2)
        return rg, rt
