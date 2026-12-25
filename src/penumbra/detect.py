# By Aditeya Natarajan.
"""Fault diagnosers that all see exactly the same residuals.

* ChiSquare: textbook windowed tests. The channel with the largest score is blamed.
* ChiSquare with replay: same alarm, but sensor blame is settled by sim.replay_vote.
* Patient replay: as above, but it waits until the evidence outweighs the cost of waiting.
* Forest: a scikit-learn random forest on 14 summary features of the same window.
"""
import json
from pathlib import Path
import numpy as np
from .params import friction

COMPONENTS = ["gyro", "tracker", "wheel0", "wheel1", "wheel2", "wheel3"]
FEATURES = ["gyro_rms", "gyro_mean", "tracker_rms", "tracker_mean", "wheel_rms", "wheel_mean",
            "wheel_rms_2nd", "wheel_vs_command", "wheel_vs_speed", "gyro_rms_short",
            "tracker_rms_short", "wheel_rms_short", "gyro_peak", "tracker_peak"]


def wh(x, k):
    """Wilson-Hilferty: turn a chi-square(k) value into an approximate standard normal score."""
    v = 2.0 / (9.0 * k)
    return (np.cbrt(x / k) - (1.0 - v)) / np.sqrt(v)


class Window:
    """Ring buffer of whitened residuals, one row per 0.5 s tick."""

    def __init__(self, p, cv, tc):
        self.p, self.cv, self.tc = p, cv, tc
        W = p.window
        self.gs, self.gq = np.zeros((W, 3)), np.zeros(W)      # gyro: scaled sum, sum of squares
        self.tr = np.zeros((W, 3))
        self.wr, self.wu, self.wo = np.zeros((W, 4)), np.zeros((W, 4)), np.zeros((W, 4))
        self.sigw = np.sqrt(2) * p.sig_tach * p.Jw / (p.slow * p.dt)
        self.n = 0
        self._reset_tick()
        self.tach0 = None

    def _reset_tick(self):
        self.a_s, self.a_q = np.zeros(3), 0.0
        self.a_u, self.a_f, self.a_o = np.zeros(4), np.zeros(4), np.zeros(4)

    def push(self, rg, rt, u_prev, tach, slow_tick):
        """u_prev is the command that was active over the step ending now."""
        p = self.p
        if self.tach0 is None:
            self.tach0 = tach
            return False
        if rg is not None:
            self.a_s = self.a_s + rg
            self.a_q += float(rg @ rg)
        self.a_u = self.a_u + u_prev
        self.a_f = self.a_f + friction(tach, self.cv, self.tc, p.stribeck)
        self.a_o = self.a_o + tach
        if not slow_tick:
            return False
        i, m = self.n % p.window, p.slow
        self.gs[i], self.gq[i] = self.a_s / np.sqrt(m), self.a_q
        self.tr[i] = 0.0 if rt is None else rt
        self.wu[i], self.wo[i] = self.a_u / m, self.a_o / m
        self.wr[i] = (p.Jw * (tach - self.tach0) / (m * p.dt) - (self.a_u - self.a_f) / m) / self.sigw
        self.tach0 = tach
        self._reset_tick()
        self.n += 1
        return self.n >= p.window

    def channel_scores(self):
        """Six scores, ordered like COMPONENTS. Each is the larger of a power and a mean test."""
        W, m = self.p.window, self.p.slow
        sg, st, sw = self.gs.sum(0), self.tr.sum(0), self.wr.sum(0)
        out = np.empty(6)
        out[0] = max(wh(self.gq.sum(), 3 * m * W), wh(sg @ sg / W, 3))
        out[1] = max(wh((self.tr ** 2).sum(), 3 * W), wh(st @ st / W, 3))
        out[2:] = np.maximum(wh((self.wr ** 2).sum(0), W), wh(sw * sw / W, 1))
        return out

    def worst_wheel(self):
        return int(np.argmax((self.wr ** 2).sum(0)))

    def features(self):
        W, m = self.p.window, self.p.slow
        rec = (np.arange(self.n - 5, self.n)) % W
        gsum, tsum = self.gs.sum(0), self.tr.sum(0)
        tq, wq = (self.tr ** 2).sum(1), self.wr ** 2
        wrms = np.sqrt(wq.sum(0) / W)
        i = int(np.argmax(wrms))
        r, u, o = self.wr[:, i], self.wu[:, i] / 1e-4, self.wo[:, i] / 100.0
        return np.array([
            np.sqrt(self.gq.sum() / (3 * m * W)), np.sqrt(gsum @ gsum / W),
            np.sqrt(tq.sum() / (3 * W)), np.sqrt(tsum @ tsum / W),
            wrms[i], abs(r.sum()) / np.sqrt(W), np.sort(wrms)[-2],
            (r @ u) / (u @ u + 1.0), (r @ o) / (o @ o + 0.1),
            np.sqrt(self.gq[rec].sum() / (15 * m)), np.sqrt(tq[rec].sum() / 15),
            np.sqrt(wq[rec, i].sum() / 5),
            np.sqrt(self.gq.max() / (3 * m)), np.sqrt(tq.max() / 3)])


class ChiSquare:
    name = "chi2"

    def __init__(self, threshold, replay=False, evidence=0.0):
        self.threshold, self.replay, self.evidence = threshold, replay, evidence

    def score(self, win):
        s = win.channel_scores()
        return float(s.max()), COMPONENTS[int(np.argmax(s))]


class Forest:
    """Random forest exported from scikit-learn to flat arrays, so single predictions are fast."""
    name = "forest"

    def __init__(self, path, threshold=None):
        d = np.load(path, allow_pickle=False)
        self.feat, self.thr, self.left, self.right = d["feat"], d["thr"], d["left"], d["right"]
        self.value, self.roots, self.depth = d["value"], d["roots"], int(d["depth"])
        self.classes = [str(c) for c in d["classes"]]
        self.threshold = threshold

    @staticmethod
    def export(model, path):
        feat, thr, left, right, value, roots, off = [], [], [], [], [], [], 0
        for est in model.estimators_:
            t = est.tree_
            idx = np.arange(t.node_count)
            leaf = t.children_left < 0
            feat.append(np.where(leaf, 0, t.feature))
            thr.append(np.where(leaf, np.inf, t.threshold))
            left.append(np.where(leaf, idx, t.children_left) + off)
            right.append(np.where(leaf, idx, t.children_right) + off)
            v = t.value[:, 0, :]
            value.append(v / v.sum(1, keepdims=True))
            roots.append(off)
            off += t.node_count
        np.savez_compressed(path, feat=np.concatenate(feat).astype(np.int16),
                            thr=np.concatenate(thr), left=np.concatenate(left).astype(np.int32),
                            right=np.concatenate(right).astype(np.int32),
                            value=np.concatenate(value).astype(np.float32),
                            roots=np.array(roots, np.int32),
                            depth=max(e.tree_.max_depth for e in model.estimators_),
                            classes=np.array(model.classes_, dtype="U20"))

    def proba(self, x):
        x = np.asarray(x, np.float32)          # scikit-learn compares in single precision
        i = self.roots
        for _ in range(self.depth):
            i = np.where(x[self.feat[i]] <= self.thr[i], self.left[i], self.right[i])
        return self.value[i].mean(0)

    def score(self, win):
        """Score is 1 - P(healthy); the blamed part comes from summed class probabilities."""
        pr = dict(zip(self.classes, self.proba(win.features())))
        groups = {g: sum(v for k, v in pr.items() if k.startswith(g))
                  for g in ("gyro", "tracker", "wheel")}
        g = max(groups, key=groups.get)
        return 1.0 - pr["none"], (f"wheel{win.worst_wheel()}" if g == "wheel" else g)


RESULTS = Path(__file__).resolve().parents[2] / "results"


def load(name, results=RESULTS):
    th = json.loads((Path(results) / "thresholds.json").read_text())
    if name in ("chi2", "replay"):
        return ChiSquare(th["chi2"], replay=name == "replay")
    if name == "patient":
        need = json.loads((Path(results) / "decision.json").read_text())["evidence"]
        return ChiSquare(th["chi2"], replay=True, evidence=need)
    return Forest(Path(results) / "forest.npz", th["forest"])
