# By Aditeya Natarajan.
"""Least-squares identification of wheel friction from commissioning telemetry."""
import numpy as np
from .params import friction


def record_spin_test(p, wheel, rng, minutes=6):
    """Bench-style test: sweep one wheel through both directions, log command and noisy speed."""
    n = int(minutes * 60 / p.dt)
    t = np.arange(n) * p.dt
    u = 3.0e-4 * np.sin(2 * np.pi * t / 90) + 1.0e-4 * np.sin(2 * np.pi * t / 23)
    Om, log = 0.0, np.empty(n)
    for k in range(n):
        log[k] = Om
        for _ in range(10):
            f = friction(Om, p.cv[wheel], p.tc[wheel], p.stribeck)
            Om += p.dt / 10 * (u[k] - f) / p.Jw
    return u, log + p.sig_tach * rng.normal(size=n)


def fit_friction(p, u, Om, stride=10):
    """Fit u - Jw dOm/dt = cv Om + tc tanh(Om/s), averaged over blocks to suppress tach noise.

    Returns the estimate [cv, tc] and its standard errors.
    """
    m = (len(u) - 1) // stride
    ub = u[:m * stride].reshape(m, stride).mean(1)
    O = Om[:m * stride].reshape(m, stride)
    dO = (Om[stride:m * stride + 1:stride] - Om[0:m * stride:stride]) / (stride * p.dt)
    X = np.column_stack([O.mean(1), np.tanh(O / p.stribeck).mean(1)])
    y = ub - p.Jw * dO
    scale = np.array([1e-7, 1e-5])
    beta, *_ = np.linalg.lstsq(X * scale, y, rcond=None)
    e = y - X * scale @ beta
    cov = (e @ e) / (m - 2) * np.linalg.inv((X * scale).T @ (X * scale))
    return beta * scale, np.sqrt(np.diag(cov)) * scale


def identify(p, seed=1):
    rng = np.random.default_rng(seed)
    out = [fit_friction(p, *record_spin_test(p, i, rng)) for i in range(4)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])
