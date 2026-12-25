# By Aditeya Natarajan.
"""Rigid satellite with four reaction wheels.

State y = [q (4), body rate w (3), wheel speeds Om (4)].
"""
import numpy as np
from .quat import cross
from .params import friction


class Plant:
    def __init__(self, p, y0, J=None, disturbance=None):
        self.p = p
        self.J = p.J if J is None else J
        self.Jinv = np.linalg.inv(self.J)
        self.y = np.array(y0, float)
        self.eff = np.ones(4)          # motor effectiveness (1 = healthy)
        self.drag = np.ones(4)         # friction multiplier (1 = healthy)
        self.dist = np.zeros(3) if disturbance is None else disturbance

    def deriv(self, y, u):
        p = self.p
        q0, q1, q2, q3, wx, wy, wz = y[:7]
        w, Om = y[4:7], y[7:]
        net = self.eff * u - self.drag * friction(Om, p.cv, p.tc, p.stribeck)
        net = np.where((np.abs(Om) >= p.wheel_max) & (net * Om > 0), 0.0, net)
        h = self.J @ w + p.A @ (p.Jw * Om)
        d = np.empty(11)
        d[0] = 0.5 * (-q1 * wx - q2 * wy - q3 * wz)
        d[1] = 0.5 * (q0 * wx + q2 * wz - q3 * wy)
        d[2] = 0.5 * (q0 * wy + q3 * wx - q1 * wz)
        d[3] = 0.5 * (q0 * wz + q1 * wy - q2 * wx)
        d[4:7] = self.Jinv @ (self.dist - p.A @ net - cross(w, h))
        d[7:] = net / p.Jw
        return d

    def step(self, u, dt=None):
        """Classical fourth-order Runge-Kutta with the motor command held constant."""
        dt = self.p.dt if dt is None else dt
        u = np.clip(u, -self.p.u_max, self.p.u_max)
        y = self.y
        k1 = self.deriv(y, u)
        k2 = self.deriv(y + 0.5 * dt * k1, u)
        k3 = self.deriv(y + 0.5 * dt * k2, u)
        k4 = self.deriv(y + dt * k3, u)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[:4] /= np.sqrt(y[:4] @ y[:4])
        self.y = y
        return y
