# By Aditeya Natarajan.
"""Every figure and every number in the report, computed from the files in results/."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .campaign import CONFIGS, scenario, setup_for
from .detect import RESULTS
from .guard import kappa
from .params import Params, DEG
from . import survival
from .sensors import KINDS, Fault
from .sim import Setup, load_friction, random_mission, run
from .stats import mcnemar, wilson
from .sysid import record_spin_test

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
REPORT = RESULTS.parent / "report"        # the report folder is self-contained, e.g. for Overleaf
FIG = REPORT / "figures"
NICE = {"none": "No fault", "gyro_drift": "Gyro drift", "gyro_stuck": "Gyro stuck",
        "tracker_stuck": "Tracker stuck", "tracker_offset": "Tracker offset",
        "wheel_loss": "Wheel torque loss", "wheel_friction": "Wheel friction"}
CFG = {"unprotected": "Unprotected", "guard only": "Guard only", "guard + chi2": "Guard +\nchi-square",
       "guard + replay": "Guard +\nreplay test",
       "guard + patient": "Guard +\npatient\nreplay", "guard + forest": "Guard +\nforest", "guard + oracle": "Guard +\nperfect\ndiagnosis"}
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "legend.frameon": False, "axes.titlesize": 9.5,
    "axes.titlelocation": "left", "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)


def pick(mc, kind):
    """First test mission where the unprotected satellite violates the sun limit and forest succeeds."""
    w = mc[mc.kind == kind].pivot(index="seed", columns="config")
    ok = w["sun_violation"]["unprotected"].astype(bool) & w["success"]["guard + forest"].astype(bool)
    return int(ok.index[ok][0]) if ok.any() else None


def example(mc):
    kind, seed = next((k, pick(mc, k)) for k in ("tracker_stuck", "gyro_stuck", "gyro_drift")
                      if pick(mc, k) is not None)
    m, f = scenario(kind, seed)
    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.4), sharex=True)
    for cfg, col, lab in (("unprotected", ORANGE, "Unprotected"),
                          ("guard + forest", BLUE, "Guard + forest")):
        r = run(m, f, setup_for(cfg), seed=seed, log=True, fric=load_friction())
        ax[0].plot(r.log["t"], r.log["phi"] / DEG, color=col, label=lab)
        ax[1].semilogy(r.log["t"], r.log["err"] / DEG, color=col)
    ax[0].axhspan(0, 30, color=GRID, alpha=0.7, lw=0)
    ax[0].text(3, 4, "keep-out zone", color=MUTED)
    for a in ax:
        a.axvline(f.t0, color=INK, lw=1, ls=":")
        a.axvline(r.alarm_time, color=INK, lw=1, ls="--")
    top = ax[0].get_ylim()[1]
    ax[0].text(f.t0 - 2, top, "fault", ha="right", va="bottom", color=MUTED)
    ax[0].text(r.alarm_time + 2, top, "diagnosed", va="bottom", color=MUTED)
    ax[0].set_ylim(0, top)
    ax[0].set_ylabel("Camera–sun angle (deg)")
    ax[1].set_ylabel("Pointing error (deg)")
    ax[1].set_xlabel("Time (s)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.88)
    save(fig, "example")
    return kind, seed, f, r


def heat(mc, col, name, title):
    t = 100 * mc.pivot_table(index="kind", columns="config", values=col, aggfunc="mean").loc[KINDS, CONFIGS]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f8fe", BLUE, "#0c3f7a"])
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.imshow(t, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", color="white" if v > 45 else INK)
    ax.set_xticks(range(len(CONFIGS)), [CFG[c] for c in CONFIGS])
    ax.set_yticks(range(len(KINDS)), [NICE[k] for k in KINDS])
    ax.tick_params(length=0, labelcolor=INK)
    ax.set_xticks(np.arange(-0.5, len(CONFIGS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(KINDS)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title)
    save(fig, name)


def delays(mc):
    kinds = KINDS[1:]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    rng = np.random.default_rng(0)
    for off, cfg, col, lab in ((-0.18, "guard + chi2", ORANGE, "Chi-square"),
                               (0.18, "guard + forest", BLUE, "Forest")):
        for i, k in enumerate(kinds):
            d = mc[(mc.kind == k) & (mc.config == cfg)].delay.dropna()
            ax.scatter(d, i + off + rng.uniform(-0.1, 0.1, len(d)), s=9, color=col, alpha=0.45, lw=0,
                       label=lab if i == 0 else None)
            if len(d):
                ax.plot([d.median()] * 2, [i + off - 0.15, i + off + 0.15], color=INK, lw=2)
    ax.set_yticks(range(len(kinds)), [NICE[k] for k in kinds])
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.invert_yaxis()
    ax.set_xlabel("Seconds from fault to alarm (black bar: median of detected faults)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, markerscale=2)
    fig.subplots_adjust(top=0.9)
    save(fig, "delays")


def confusion(mc):
    rows, cols = ["gyro", "tracker", "wheel"], ["gyro", "tracker", "right wheel", "wrong wheel", "no decision"]
    out = {}
    fig, axes = plt.subplots(4, 1, figsize=(5.2, 7.0), sharex=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f3f8fe", BLUE, "#0c3f7a"])
    for ax, cfg, title in zip(axes, ("guard + chi2", "guard + replay", "guard + patient", "guard + forest"),
                               ("Chi-square", "Chi-square alarm + replay test", "Patient replay test", "Forest")):
        d = mc[(mc.config == cfg) & (mc.kind != "none") & ~mc.false_alarm]
        M = np.zeros((3, 5))
        for c, b in zip(d.component, d.blamed.fillna("")):
            i = rows.index(c.rstrip("0123"))
            j = 4 if not b else 2 if b == c and i == 2 else 3 if b.startswith("wheel") else cols.index(b)
            M[i, j] += 1
        M = 100 * M / M.sum(1, keepdims=True)
        out[cfg] = M
        ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(3):
            for j in range(5):
                ax.text(j, i, f"{M[i, j]:.0f}%", ha="center", va="center",
                        color="white" if M[i, j] > 45 else INK, fontsize=8)
        ax.set_xticks(range(5), [c.capitalize() for c in cols])
        ax.set_yticks(range(3), [r.capitalize() for r in rows])
        ax.set_title(title)
        ax.grid(False)
        ax.tick_params(length=0, labelcolor=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.supylabel("Part that failed", fontsize=9)
    axes[-1].set_xlabel("Part blamed")
    fig.tight_layout()
    save(fig, "confusion")
    return out


def phase(p):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    d = np.linspace(-2, 60, 400)
    k = np.array([kappa(x * DEG, p.a_brake)[0] for x in d]) / DEG
    for guard, col, lab in ((False, ORANGE, "Hostile, no guard"), (True, BLUE, "Hostile, guarded")):
        for s in range(8):
            m = random_mission(p, np.random.default_rng(700 + s), legs=1)
            L = run(m, setup=Setup(guard, hostile=True), seed=s, log=True).log
            ph = L["phi"] / DEG
            ax.plot(ph, np.gradient(ph, p.dt), color=col, lw=1, alpha=0.75, label=lab if s == 0 else None)
    ax.plot(d + 32, -k, color=INK, lw=1.5, ls="--", label="Barrier H = 0")
    ax.axvspan(0, 30, color=GRID, alpha=0.7, lw=0)
    ax.text(8, 1.2, "keep-out zone", color=MUTED)
    ax.set_xlim(0, 90)
    ax.set_ylim(-4, 2)
    ax.set_xlabel("Camera–sun angle (deg)")
    ax.set_ylabel("Rate of change (deg/s)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.subplots_adjust(top=0.88)
    save(fig, "phase")


def friction_fig(p):
    fr = json.loads((RESULTS / "friction.json").read_text())
    u, Om = record_spin_test(p, 0, np.random.default_rng(1))
    s = 10
    n = (len(u) - 1) // s
    y = u[:n * s].reshape(n, s).mean(1) - p.Jw * (Om[s:n * s + 1:s] - Om[0:n * s:s]) / (s * p.dt)
    x = Om[:n * s].reshape(n, s).mean(1)
    g = np.linspace(x.min(), x.max(), 500)
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    ax.scatter(x, y * 1e6, s=8, color=BLUE, alpha=0.5, lw=0, label="Telemetry (1 s averages)")
    ax.plot(g, 1e6 * (fr["cv"][0] * g + fr["tc"][0] * np.tanh(g / p.stribeck)), color=ORANGE,
            label="Least-squares fit")
    ax.set_xlabel("Wheel speed (rad/s)")
    ax.set_ylabel("Friction torque (µN m)")
    ax.legend(loc="upper left")
    save(fig, "friction")


def _need():
    return json.loads((RESULTS / "decision.json").read_text())["evidence"]


def survival_map(p):
    """Predicted limits (lines) and the outcome of simulated missions (points)."""
    d = pd.read_csv(RESULTS / "race.csv")
    r = np.geomspace(2e-5, 5e-3, 40)
    pred = [survival.race(p, x, _need()) for x in r]
    line = {k: np.array([q[k] for q in pred]) / DEG for k in ("wait", "wrong", "right")}
    top = 150
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.fill_between(r, line["wait"], np.minimum(line["wrong"], top), color=BLUE, alpha=0.09, lw=0)
    ax.fill_between(r, 0.02, line["wait"], color=ORANGE, alpha=0.11, lw=0)
    ax.plot(r, line["wait"], color=ORANGE, label="Limit if it does nothing")
    ax.plot(r, line["wrong"], color=BLUE, label="Limit if it drops the healthy tracker")
    t = d.pivot(index="seed", columns="policy", values="violated").astype(bool)
    g = d[d.policy == "wait"].set_index("seed").loc[t.index]
    for mask, mk, col, lab in ((~t.wrong & ~t.wait, "o", MUTED, "Safe either way"),
                               (t.wrong & ~t.wait, "s", BLUE, "Lost only after the wrong decision"),
                               (t.wait, "^", ORANGE, "Lost by doing nothing")):
        ax.scatter(g.rate[mask], g.margin_deg[mask], s=20, marker=mk, color=col, lw=0.6, edgecolor="white",
                   label=lab, zorder=3)
    ax.set(xscale="log", yscale="log", xlim=(2e-5, 5e-3), ylim=(0.025, top))
    ax.set_xlabel("Gyro drift rate (rad/s²)")
    ax.set_ylabel("Starting distance from sun zone (deg)")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(top=0.83)
    save(fig, "survival_map")


def certainty(p):
    c = json.loads((RESULTS / "decision.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.8))
    a = np.geomspace(1e-5, 0.3, 300)
    step = c["wait"] / c["checks"]
    ax[0].plot(a, 100 * a * c["wrong"], color=ORANGE, ls="--", label="Wrong decision")
    ax[0].plot(a, 100 * step * np.log(1 / a), color=BLUE, ls=":", label="Waiting")
    ax[0].plot(a, 100 * (a * c["wrong"] + step * np.log(1 / a)), color=INK, label="Total")
    ax[0].axvline(c["error_probability"], color=MUTED, lw=1)
    ax[0].set(xscale="log", yscale="log", ylim=(1e-2, 10))
    ax[0].set_xlabel("Accepted chance of a wrong decision")
    ax[0].set_ylabel("Added risk of sun exposure (%)")
    ax[0].legend(loc="upper left", fontsize=8)
    d = pd.read_csv(RESULTS / "race.csv")
    d = d[d.policy == "right"]
    r = np.geomspace(2e-5, 5e-3, 300)
    ax[1].scatter(d.rate, d.sure, s=9, color=BLUE, alpha=0.55, lw=0, label="Simulated")
    ax[1].plot(r, [survival.race(p, x, _need(), 20.0)["sure"] for x in r], color=ORANGE, label="Predicted")
    ax[1].set(xscale="log")
    ax[1].set_ylim(0)
    ax[1].set_xlabel("Gyro drift rate (rad/s²)")
    ax[1].set_ylabel("Time to be sure (s)")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "certainty")


def wiggle_fig(p):
    w = survival.best_wiggle(p)
    m = random_mission(p, np.random.default_rng(42), legs=2)
    t = np.arange(len(w["angle"])) * p.dt
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.7))
    ax[0].plot(t, w["angle"] / DEG, color=INK, lw=1.2, label="Planned turn")
    ax[1].plot(t, w["rate"] / DEG, color=INK, lw=1.2)
    for a, i, s, kind in ((ax[0], 1, p.slow, "tracker_stuck"), (ax[1], 0, 1, "gyro_stuck")):
        for k, col, mk, lab in (("none", BLUE, "o", "Healthy sensor"), (kind, ORANGE, "^", "Stuck sensor")):
            r = run(m, Fault(k, 60.0 if k != "none" else 1e9), Setup(True, "none", wiggle=w), seed=1,
                    fric=load_friction())
            y = np.array([v[0] for v in r.wiggles[0][i]]) / DEG
            x = np.array([v[1] for v in r.wiggles[0][i]]) / DEG
            a.scatter(t[::s], y - y.mean() + x.mean(), s=11, marker=mk, color=col, lw=0, alpha=0.8, label=lab)
        a.set_xlabel("Time (s)")
    ax[0].set_ylabel("Star tracker angle (deg)")
    ax[1].set_ylabel("Gyro rate (deg/s)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "wiggle")


def tails_fig():
    d = pd.DataFrame(json.loads((RESULTS / "tails.json").read_text())["at_threshold"])
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    ax.semilogy(100 * (d.noise - 1), d.tracker, color=BLUE, marker="o", ms=4, label="Star tracker")
    ax.semilogy(100 * (d.noise - 1), d.gyro, color=ORANGE, marker="^", ms=4, label="Gyro")
    ax.set_xlabel("Sensor noise above the assumed level (%)")
    ax.set_ylabel("False alarm probability\nper check")
    ax.legend(loc="lower right")
    save(fig, "tails")


def survival_numbers(mc, N):
    p = Params()
    c = json.loads((RESULTS / "decision.json").read_text())
    N["CostWait"], N["CostWrong"] = f"{100 * c['wait']:.1f}", f"{100 * c['wrong']:.1f}"
    N["CostRuns"], N["CostChecks"] = str(c["runs"]), f"{c['checks']:.0f}"
    N["LastChance"], N["ErrProb"] = f"{100 * c['last_chance']:.0f}", f"{c['error_probability']:.4f}"
    N["Evidence"], N["SurePct"] = f"{c['evidence']:.1f}", f"{100 * (1 - c['error_probability']):.1f}"
    q = survival.race(p, 5e-4, c["evidence"])
    N["DriftWait"], N["DriftSure"] = f"{q['wait'] / DEG:.1f}", f"{q['sure']:.1f}"
    N["DriftWrong"], N["DriftRight"] = f"{q['wrong'] / DEG:.0f}", f"{q['right'] / DEG:.2f}"
    q = survival.race(p, 2e-5, c["evidence"])
    N["SlowWait"], N["SlowSure"] = f"{q['wait'] / DEG:.2f}", f"{q['sure']:.1f}"
    d = pd.read_csv(RESULTS / "race.csv")
    ok = d.violated == d.predicted_violation
    N["RaceRuns"], N["RaceOk"], N["RaceN"] = str(len(d)), str(int(ok.sum())), str(d.seed.nunique())
    for k in ("wait", "wrong", "right"):
        N["RaceViol" + k.capitalize()] = str(int(d[d.policy == k].violated.sum()))
    e = (d.sure - d.predicted_sure).dropna()
    N["SureErr"] = f"{np.abs(e).median():.1f}"
    ratio = d[d.policy == "wait"].excursion_deg / d[d.policy == "wait"].predicted_deg
    N["WaitErrMed"] = f"{100 * np.abs(ratio - 1).median():.1f}"
    w = survival.best_wiggle(p)
    N["WigE"], N["WigMin"] = f"{w['energy'].min():,.0f}".replace(",", "{,}"), \
        f"{0.2 * np.sqrt(2 * c['evidence'] / w['energy'].min()):.3f}"
    v = pd.read_csv(RESULTS / "wiggle.csv")
    N["WigN"] = str(v.seed.nunique() // 3)
    for kind, tag in (("gyro_stuck", "Gyro"), ("tracker_stuck", "Track"), ("none", "None")):
        for use, u in ((False, "Off"), (True, "On")):
            g = v[(v.kind == kind) & (v.wiggle == use)]
            N[f"Wig{tag}Before{u}"], N[f"Wig{tag}Ok{u}"] = str(int(g.before_turn.sum())), str(int(g.success.sum()))
            N[f"Wig{tag}Viol{u}"], N[f"Wig{tag}Alarm{u}"] = str(int(g.sun_violation.sum())), str(int(g.alarm.notna().sum()))
    s = json.loads((RESULTS / "tails.json").read_text())
    for x, tag in zip(s["check"], ("A", "B", "C")):
        N["TailSim" + tag], N["TailSe" + tag] = f"{100 * x['simulated']:.2f}", f"{100 * x['se']:.2f}"
        N["TailEx" + tag] = f"{100 * x['exact']:.2f}"
    a = {round(x["noise"], 3): x for x in s["at_threshold"]}
    N["TailBase"], N["TailTen"] = pvalue(a[1.0]["tracker"]), pvalue(a[1.1]["tracker"])
    N["TailGrow"] = f"{float(format(a[1.1]['tracker'] / a[1.0]['tracker'], '.1g')):.0f}"
    F = mc[mc.kind != "none"]
    f = F[F.config == "guard + patient"]
    un = f[f.blamed.fillna("") == ""]
    N["PatNone"], N["PatNoneOk"] = str(len(un)), str(int(un.success.sum()))
    N["PatNoneDrift"] = str(int((un.kind == "gyro_drift").sum()))
    N["PatWrongSensor"] = str(int(f.blamed.isin(["gyro", "tracker"]).sum() - (f.correct & f.blamed.isin(["gyro", "tracker"])).sum()))
    sens = f[f.component.isin(["gyro", "tracker"])]
    N["PatSensors"] = str(len(sens))
    by = lambda d, c: d[d.config == c].sort_values(["kind", "seed"]).success
    for rival, tag in (("guard + replay", "PatRep"), ("guard + forest", "PatFor")):
        x, y, pv = mcnemar(by(F, "guard + patient"), by(F, rival))
        N[f"Mc{tag}A"], N[f"Mc{tag}B"], N[f"Mc{tag}P"] = str(x), str(y), pvalue(pv)
    C = pd.read_csv(RESULTS / "confirm.csv")
    Cf, Cz = C[C.kind != "none"], C[C.kind == "none"]
    for cfg, tag in (("guard + replay", "Rep"), ("guard + patient", "Pat"), ("guard + forest", "For")):
        g = Cf[Cf.config == cfg]
        lo, hi = wilson(int(g.success.sum()), len(g))
        N[f"New{tag}"], N[f"New{tag}Lo"], N[f"New{tag}Hi"] = (f"{100 * v:.1f}" for v in (g.success.mean(), lo, hi))
        N[f"New{tag}Viol"], N[f"New{tag}Correct"] = str(int(g.sun_violation.sum())), f"{100 * g.correct.mean():.1f}"
        N[f"New{tag}FA"] = f"{100 * (Cz[Cz.config == cfg].blamed.fillna('') != '').mean():.1f}"
    for rival, tag in (("guard + replay", "NewPatRep"), ("guard + forest", "NewPatFor")):
        x, y, pv = mcnemar(by(Cf, "guard + patient"), by(Cf, rival))
        N[f"Mc{tag}A"], N[f"Mc{tag}B"], N[f"Mc{tag}P"] = str(x), str(y), pvalue(pv)
    g = pd.concat([f[f.component != "none"], Cf[Cf.config == "guard + patient"]])
    k = int(g.sun_violation.sum())
    N["PatPooledViol"], N["PatPooledN"], N["PatPooledHi"] = str(k), str(len(g)), f"{100 * wilson(k, len(g))[1]:.1f}"


def pvalue(p):
    if p >= 0.01:
        return f"{p:.2f}"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.0e}".split("e")
    return r"%s \times 10^{%d}" % (m, int(e))


def numbers(mc, conf, search, ex):
    """Write LaTeX macros and a JSON summary, so no result is ever typed by hand."""
    N, S = {}, {}
    F = mc[mc.kind != "none"]
    Z = mc[mc.kind == "none"]
    pct = lambda v: f"{100 * v:.1f}"
    key = dict(zip(CONFIGS, ("Unp", "Grd", "Chi", "Rep", "Pat", "For", "Ora")))
    for c in CONFIGS:
        f, z = F[F.config == c], Z[Z.config == c]
        for tag, col in (("Success", "success"), ("Violation", "sun_violation")):
            k, n = int(f[col].sum()), len(f)
            lo, hi = wilson(k, n)
            N[f"{tag}{key[c]}"], N[f"{tag}{key[c]}Lo"], N[f"{tag}{key[c]}Hi"] = pct(k / n), pct(lo), pct(hi)
            N[f"{tag}{key[c]}Count"] = str(k)
        N[f"NoFaultSuccess{key[c]}"] = pct(z.success.mean())
        if c in ("guard + chi2", "guard + replay", "guard + patient", "guard + forest"):
            k = int((z.blamed.fillna("") != "").sum())
            lo, hi = wilson(k, len(z))
            N[f"FA{key[c]}"], N[f"FA{key[c]}Lo"], N[f"FA{key[c]}Hi"] = pct(k / len(z)), pct(lo), pct(hi)
            N[f"FACount{key[c]}"] = str(k)
            N[f"Correct{key[c]}"] = pct(f.correct.mean())
            N[f"Detected{key[c]}"] = pct(f.delay.notna().mean())
            bad = f[f.sun_violation]
            N[f"WrongViol{key[c]}"] = str(int((~bad.correct).sum()))
            N[f"Delay{key[c]}"] = f"{f.delay.median():.1f}"
    by = {c: F[F.config == c].sort_values(["kind", "seed"]) for c in CONFIGS}
    for rival in ("guard + chi2", "guard + replay"):
        for tag, col in (("Success", "success"), ("Correct", "correct")):
            a, b, pv = mcnemar(by["guard + forest"][col], by[rival][col])
            t = f"Mc{tag}{key[rival]}"
            N[t + "Forest"], N[t + "Rival"], N[t + "P"] = str(a), str(b), pvalue(pv)
    a, b, _ = mcnemar(F[F.config == "guard only"].sort_values(["kind", "seed"]).success,
                      F[F.config == "unprotected"].sort_values(["kind", "seed"]).success)
    N["GuardOnlyBetter"], N["GuardOnlyWorse"] = str(a), str(b)
    for kind, tag in (("gyro_stuck", "GyroStuck"), ("gyro_drift", "GyroDrift"), ("tracker_offset", "Offset")):
        for c in CONFIGS:
            g = F[(F.kind == kind) & (F.config == c)]
            N[f"{tag}Viol{key[c]}"] = f"{100 * g.sun_violation.mean():.0f}"
            N[f"{tag}Ok{key[c]}"] = f"{100 * g.success.mean():.0f}"
    N["OraFailures"] = str(int((~F[F.config == "guard + oracle"].success).sum()))
    N["NFault"], N["NNone"] = str(len(F) // len(CONFIGS)), str(len(Z) // len(CONFIGS))
    N["NRuns"], N["NPerKind"] = f"{len(mc):,}".replace(",", "{,}"), str(len(F) // len(CONFIGS) // 6)
    for (n, r), t in zip(search.items(), ("Hostile", "OffHostile", "StuckRep", "StuckFor", "StuckPat")):
        N[f"Worst{t}"], N[f"WorstBad{t}"] = f"{r['worst_deg']:.1f}", str(r["violations"])
        N[f"Evals{t}"] = str(r["evaluations"])
    tr = json.loads((RESULTS / "training.json").read_text())
    th = json.loads((RESULTS / "thresholds.json").read_text())
    fr = json.loads((RESULTS / "friction.json").read_text())
    N["TrainWindows"], N["TrainRuns"] = f"{tr['windows']:,}".replace(",", "{,}"), str(tr["runs"])
    N["WindowAcc"], N["CalibRuns"] = pct(tr["held_out_window_accuracy"]), str(th["runs"])
    N["ThChi"], N["ThFor"] = f"{th['chi2']:.2f}", f"{th['forest']:.3f}"
    e = max(abs(np.array(fr["cv"]) / fr["cv_true"] - 1).max(), abs(np.array(fr["tc"]) / fr["tc_true"] - 1).max())
    N["FricErr"] = pct(e)
    kind, _, f, r = ex
    N["ExKind"], N["ExTime"], N["ExDelay"] = NICE[kind].lower(), f"{f.t0:.0f}", f"{r.alarm_time - f.t0:.1f}"
    survival_numbers(mc, N)
    S["macros"] = N
    S["success"] = mc.pivot_table(index="kind", columns="config", values="success").to_dict()
    S["violation"] = mc.pivot_table(index="kind", columns="config", values="sun_violation").to_dict()
    S["correct"] = mc.pivot_table(index="kind", columns="config", values="correct").to_dict()
    S["median_delay"] = F.pivot_table(index="kind", columns="config", values="delay", aggfunc="median").to_dict()
    S["confusion"] = {k: v.tolist() for k, v in conf.items()}
    (RESULTS / "summary.json").write_text(json.dumps(S, indent=1))
    (REPORT / "numbers.tex").write_text("% Generated by scripts/reproduce.py figures. Do not edit.\n" + "".join(
        r"\newcommand{\res%s}{%s}" % (k, v) + "\n" for k, v in N.items()))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    p, mc = Params(), pd.read_csv(RESULTS / "montecarlo.csv")
    ex = example(mc)
    heat(mc, "success", "success", "Missions that ended on target and never broke the sun limit")
    heat(mc, "sun_violation", "violation", "Missions where the camera came within 30° of the sun")
    delays(mc)
    conf = confusion(mc)
    phase(p)
    friction_fig(p)
    survival_map(p)
    certainty(p)
    wiggle_fig(p)
    tails_fig()
    search = json.loads((RESULTS / "search.json").read_text())
    numbers(mc, conf, search, ex)
