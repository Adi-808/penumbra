# By Aditeya Natarajan.
"""How sure, and how soon? The mathematics of surviving a fault (report section 7).

A sensor fault adds a known signal f to a measurement. The filter is linear for small errors, so the
mean error e and the mean whitened residual s it causes follow the same recursion as the filter:

    e <- F e,    s = L^-1 (H e + f),    e <- e - K (H e + f),    S = L L'

Everything here comes from that recursion: the evidence a fault generates (sum of |s|^2 / 2), the
drift it causes, the turn that best exposes it, and the exact false alarm probability.
"""
import math
import numpy as np
from .control import lqr_gains
from .mekf import Mekf, I9
from .params import DEG

KP, KD = lqr_gains()[0] / lqr_gains()[1], lqr_gains()[1]
HG, HT = Mekf.H_GYRO, Mekf.H_ST


# ---------------------------------------------------------------- linearised filter
class MeanFilter:
    """Covariance and gains of the flight filter for a satellite holding still."""

    def __init__(self, p, settle=60.0):
        self.p = p
        m = Mekf(p, np.array([1.0, 0, 0, 0]))
        self.P, self.Q = m.P, m.Q
        self.F = I9.copy()
        self.F[0:3, 3:6] = p.dt * np.eye(3)
        self.k, self.use_gyro, self.use_tracker = 0, True, True
        self.e = np.zeros(9)
        for _ in range(int(round(settle / p.dt))):
            self.step()

    def step(self, fg=0.0, ft=0.0):
        """Advance one sample with mean faults fg, ft. Returns the mean whitened residuals."""
        p = self.p
        self.e = self.F @ self.e
        self.P = self.F @ self.P @ self.F.T + self.Q
        out = [None, None]
        for i, (H, f, var, on) in enumerate((
                (HG, fg, p.sig_gyro ** 2, self.use_gyro),
                (HT, ft, p.sig_st ** 2, self.use_tracker and self.k % p.slow == 0))):
            if on:
                S = H @ self.P @ H.T + var * np.eye(3)
                K = np.linalg.solve(S, H @ self.P).T
                r = H @ self.e + f
                self.e = self.e - K @ r
                M = I9 - K @ H
                self.P = M @ self.P @ M.T + var * K @ K.T
                out[i] = np.linalg.solve(np.linalg.cholesky(S), r)
        self.k += 1
        return out


def drift_response(p, rate, duration, axis=0, settle=60.0, drop_tracker_at=None):
    """Mean filter error (true minus estimate) and accumulated evidence after a gyro drift starts."""
    f = MeanFilter(p, settle)
    v = np.eye(3)[axis]
    n = int(round(duration / p.dt))
    E, ev, total = np.zeros((n, 3)), np.zeros(n), 0.0
    for k in range(n):
        if drop_tracker_at is not None and k * p.dt >= drop_tracker_at:
            f.use_tracker = False
        for s in f.step(fg=rate * k * p.dt * v):
            total += 0.0 if s is None else 0.5 * float(s @ s)
        E[k], ev[k] = f.e[[axis, 3 + axis, 6 + axis]], total
    return E, ev


# ---------------------------------------------------------------- how sure
def certainty_needed(wrong, wait_per_check, info_per_check=1.0):
    """Evidence (log-odds) at which acting beats waiting.

    Acting with error probability a costs a * wrong. Collecting ln(1/a) of evidence costs
    wait_per_check * ln(1/a) / info_per_check. The sum is smallest at a = wait / (info * wrong).
    """
    a = min(0.5, wait_per_check / (info_per_check * wrong))
    return math.log((1 - a) / a), a


def last_chance(wrong, wait):
    """Smallest probability of being right that justifies acting when waiting means never acting."""
    return wrong / (wrong + wait)


class DriftWatch:
    """Best possible test for one known fault: a sequential likelihood ratio against 'healthy'.

    Used to check the predicted time to be sure. It is told the drift rate and start time, so it is
    a yardstick and not a practical diagnoser.
    """

    def __init__(self, p, fault, evidence, action="gyro"):
        self.f, self.fault, self.need, self.action = MeanFilter(p), fault, evidence, action
        self.v, self.llr = np.eye(3)[fault.index], 0.0

    def watch(self, t, rg, rt):
        if t < self.fault.t0:
            return None
        s = self.f.step(fg=self.fault.size * (t - self.fault.t0) * self.v)
        for mean, r in zip(s, (rg, rt)):
            if mean is not None and r is not None:
                self.llr += float(mean @ r) - 0.5 * float(mean @ mean)
        return self.action if self.llr >= self.need else None


# ---------------------------------------------------------------- how soon
def simple_drift(b, k, t):
    """Solution of theta' = b - k theta with theta(0) = 0."""
    return b / k * -np.expm1(-k * np.asarray(t, float))


def simple_time_to_danger(b, k, m):
    """When simple_drift reaches m; infinite if it settles before that."""
    return math.inf if b <= k * m else -math.log1p(-k * m / b) / k


def pointing_response(p, E, recover_at=None):
    """True pointing error when the controller trusts an estimate with error E[:, (angle, rate)].

    One axis: theta'' = KD (wd - (w - e_w)), wd = -KP (theta - e_theta), limited to the slew rate.
    After recover_at the filter has been rewound and its error is zero.
    """
    th = w = 0.0
    out = np.empty(len(E))
    for k, (a, b) in enumerate(E[:, :2]):
        if recover_at is not None and k * p.dt >= recover_at:
            a = b = 0.0
        wd = min(max(-KP * (th - a), -p.rate_max), p.rate_max)
        acc = KD * (wd - (w - b))
        th += p.dt * w + 0.5 * p.dt ** 2 * acc
        w += p.dt * acc
        out[k] = th
    return out


def race(p, rate, need, horizon=120.0):
    """Predicted fate of a satellite whose gyro drifts at `rate`, in radians of margin used up.

    Returns the time to be sure and the largest excursion if nothing is done, if the gyro is dropped
    once sure, and if the healthy tracker is dropped at that moment instead.
    """
    E, ev = drift_response(p, rate, horizon)
    hit = np.nonzero(ev >= need)[0]
    sure = hit[0] * p.dt if len(hit) else math.inf
    wait = np.abs(pointing_response(p, E)).max()
    right = np.abs(pointing_response(p, E, sure)).max()
    W, _ = drift_response(p, rate, horizon, drop_tracker_at=sure)
    return dict(sure=sure, wait=wait, right=right, wrong=np.abs(pointing_response(p, W)).max())


# ---------------------------------------------------------------- the diagnostic wiggle
def motion_matrices(p, n=100):
    """Rate and angle at samples 0..n-1 as matrices acting on a vector of n accelerations."""
    L = p.dt * np.tril(np.ones((n, n)), -1)
    return L, L @ L + 0.5 * p.dt * L


def best_wiggle(p, n=100, peak=0.2 * DEG):
    """Turn that starts and ends at rest in the same place and best exposes a stuck sensor.

    A stuck gyro misses the rate and a stuck tracker misses the angle, both known up to a constant.
    The signal energy each one misses is a quadratic form a'Ma in the accelerations. For a fixed
    control effort |a|^2 its largest value is an eigenvalue. The weaker of the two is maximised by
    mixing the matrices: the mixture's top eigenvalue is an upper bound for every turn, so equality
    proves that the turn is optimal.
    """
    from scipy.linalg import null_space
    from scipy.optimize import minimize_scalar
    W, T = motion_matrices(p, n)
    ends = np.vstack([p.dt * np.ones(n), p.dt ** 2 * (n - np.arange(n) - 0.5)])   # final rate, angle
    Z = null_space(ends)

    def energy(X, sigma):
        X = (X - X.mean(0)) @ Z / sigma              # the unknown constant removes the mean
        return X.T @ X
    M = [energy(W, p.sig_gyro), energy(T[::p.slow], p.sig_st)]

    def top(mu):
        val, vec = np.linalg.eigh(mu * M[0] + (1 - mu) * M[1])
        return val[-1], vec[:, -1]
    mu = min((0.0, 1.0, minimize_scalar(lambda v: top(v)[0], bounds=(0, 1), method="bounded").x),
             key=lambda v: top(v)[0])
    bound, y = top(mu)
    a = Z @ y
    a *= np.sign((T @ a)[n // 2])
    scale = peak / np.abs(T @ a).max()
    e = np.array([y @ m @ y for m in M]) * scale ** 2
    return dict(acc=a * scale, angle=T @ a * scale, rate=W @ a * scale, energy=e, bound=bound * scale ** 2,
                weight=float(mu))


def follow_gain(measured, planned):
    """Least-squares size of the planned motion in a measurement with an unknown constant offset.

    One if the sensor followed the turn, zero if it is stuck. The likelihood ratio between the two
    is energy * (gain - 1/2), so one half is the fair threshold.
    """
    x = np.asarray(planned) - np.mean(planned)
    return float(x @ measured / (x @ x))


# ---------------------------------------------------------------- exact false alarm probability
def weighted_chi2_tail(x, lam, points=4001):
    """P(sum lam_i Z_i^2 > x) for independent standard normals Z_i.

    The moment generating function is prod (1 - 2 lam_i z)^(-1/2). Its inversion integral
    (1 / 2 pi i) * integral of exp(K(z) - x z) / z dz is defined on a vertical line. The line is moved
    to the saddle point and bent to the right into the parabola z = c + i y + b y^2, where exp(-x z)
    makes the integrand decay fast. The branch cut on the real axis stays inside the parabola.
    """
    lam = np.asarray(lam, float)
    lam = lam[lam > 1e-12 * lam.max()]
    if x <= lam.sum():
        raise ValueError("only the upper tail (x above the mean) is supported")

    def slope(z):
        return np.sum(lam / (1 - 2 * lam * z)) - x - 1 / z
    lo, hi = 0.0, 0.5 / lam.max()                  # slope runs from -inf to +inf in between
    for _ in range(200):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if slope(c) < 0 else (lo, c)
    curve = np.sum(2 * lam ** 2 / (1 - 2 * lam * c) ** 2) + 1 / c ** 2
    u = np.linspace(0, 6, points)                  # sinh spacing: fine near the saddle, then coarser
    y, dy = np.sinh(u) / math.sqrt(curve), np.cosh(u) / math.sqrt(curve)
    bend = 0.2 * math.sqrt(curve)
    z = c + 1j * y + bend * y ** 2
    logf = -0.5 * np.log(1 - 2 * np.outer(z, lam)).sum(1) - x * z - np.log(z)
    f = (np.exp(logf) * (1 - 2j * bend * y)).real * dy        # dz / i = (1 - 2 i b y) dy
    h = u[1] - u[0]
    return float(h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum()) / math.pi)


def residual_spectrum(p, noise=1.0, channel="tracker", warm=600):
    """Eigenvalues of the covariance of one window of residuals from a healthy satellite.

    The gyro and tracker are `noise` times noisier than the filter assumes. Wheel speed noise enters
    as a difference of neighbouring samples, which the filter treats as independent.
    """
    total = warm + p.window * p.slow
    f = MeanFilter(p, 0.0)
    JA = p.Jw * np.linalg.inv(p.J) @ p.A
    size = 9 + 13 * (total + 1)                   # start error, then bias, gyro, tracker, wheel noise
    A = np.zeros((9, size))
    A[:, :9] = np.linalg.cholesky(f.P)
    rows = []
    for k in range(total):
        c = 9 + 13 * (k + 1)
        A = f.F @ A
        for col, sign in ((c + 9, 1.0), (c - 13 + 9, -1.0)):
            A[3:6, col:col + 4] += sign * p.sig_tach * JA
            A[0:3, col:col + 4] += sign * p.sig_tach * JA * 0.5 * p.dt
        A[6:9, c:c + 3] += p.sig_bias * np.eye(3)
        f.P = f.F @ f.P @ f.F.T + f.Q
        for H, sig, off, name in ((HG, p.sig_gyro, 3, "gyro"), (HT, p.sig_st, 6, "tracker")):
            if name == "tracker" and k % p.slow:
                continue
            S = H @ f.P @ H.T + sig ** 2 * np.eye(3)
            K = np.linalg.solve(S, H @ f.P).T
            r = H @ A
            r[:, c + off:c + off + 3] += noise * sig * np.eye(3)
            A = A - K @ r
            M = I9 - K @ H
            f.P = M @ f.P @ M.T + sig ** 2 * K @ K.T
            if name == channel and k >= warm:
                rows.append(np.linalg.solve(np.linalg.cholesky(S), r))
    G = np.vstack(rows)
    return np.linalg.eigvalsh(G @ G.T)


def wh_inverse(z, k):
    """Statistic x whose Wilson-Hilferty score is z."""
    v = 2.0 / (9.0 * k)
    return k * (z * math.sqrt(v) + 1 - v) ** 3


def false_alarm_probability(p, score, noise, channel="tracker"):
    """Exact chance that one check of the scatter statistic exceeds the given score."""
    lam = residual_spectrum(p, noise, channel)
    return weighted_chi2_tail(wh_inverse(score, len(lam)), lam)
