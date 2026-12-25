# By Aditeya Natarajan.
"""Log selected test missions to SQLite and build a self-contained dashboard from SQL queries."""
import json
import sqlite3
from pathlib import Path
import pandas as pd
from .campaign import scenario, setup_for
from .detect import RESULTS
from .params import DEG
from .sensors import KINDS
from .sim import load_friction, run

SCHEMA = """
CREATE TABLE run (id INTEGER PRIMARY KEY, kind TEXT, seed INTEGER, config TEXT, fault_time REAL,
                  min_sun_deg REAL, final_deg REAL, success INTEGER, note TEXT);
CREATE TABLE sample (run_id INTEGER REFERENCES run(id), t REAL, sun_deg REAL, error_deg REAL,
                     guard INTEGER, wheel0 REAL, wheel1 REAL, wheel2 REAL, wheel3 REAL,
                     PRIMARY KEY (run_id, t)) WITHOUT ROWID;
CREATE TABLE event (run_id INTEGER REFERENCES run(id), t REAL, name TEXT, detail TEXT);
CREATE TABLE montecarlo (kind TEXT, seed INTEGER, config TEXT, success INTEGER, sun_violation INTEGER,
                         correct INTEGER, delay REAL);
CREATE INDEX event_run ON event(run_id);
"""
TEMPLATE = Path(__file__).with_name("dashboard.html")


def choose(mc):
    """One rescued mission per fault, plus one the forest version failed, so failures are visible."""
    out = []
    for k in ["tracker_stuck", *[k for k in KINDS[1:] if k != "tracker_stuck"]]:
        g = mc[mc.kind == k]
        w = g.pivot(index="seed", columns="config", values="success").astype(bool)
        sun = g.pivot(index="seed", columns="config", values="sun_violation").astype(bool)
        good = w.index[~w["unprotected"] & w["guard + forest"]]
        dramatic = good[sun["unprotected"][good]]             # prefer one that broke the sun limit
        good = dramatic if len(dramatic) else good
        out.append((k, int(good[0] if len(good) else w.index[0]), "rescued" if len(good) else "typical"))
    bad = mc[(mc.config == "guard + forest") & (mc.kind != "none") & ~mc.success]
    if len(bad):
        out.append((bad.iloc[0].kind, int(bad.iloc[0].seed), "failure case"))
    return out


def build_db(path):
    mc = pd.read_csv(RESULTS / "montecarlo.csv")
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    rid = 0
    for kind, seed, note in choose(mc):
        m, f = scenario(kind, seed)
        for cfg in ("unprotected", "guard + forest"):
            rid += 1
            r = run(m, f, setup_for(cfg), seed=seed, log=True, fric=load_friction())
            ok = r.min_sun_angle >= 30 * DEG and r.final_error < 0.5 * DEG
            db.execute("INSERT INTO run VALUES (?,?,?,?,?,?,?,?,?)", (rid, kind, seed, cfg, f.t0,
                       r.min_sun_angle / DEG, r.final_error / DEG, int(ok), note))
            L = r.log
            db.executemany("INSERT INTO sample VALUES (?,?,?,?,?,?,?,?,?)", [
                (rid, round(float(L["t"][i]), 1), float(L["phi"][i] / DEG), float(L["err"][i] / DEG),
                 int(L["guard"][i]), *map(float, L["wheel"][i])) for i in range(0, len(L["t"]), 5)])
            db.execute("INSERT INTO event VALUES (?,?,?,?)", (rid, f.t0, "fault", f.component))
            if r.alarm_time is not None:
                db.execute("INSERT INTO event VALUES (?,?,?,?)", (rid, r.alarm_time, "diagnosed", r.blamed))
    cols = ["kind", "seed", "config", "success", "sun_violation", "correct", "delay"]
    mc[cols].astype({"success": int, "sun_violation": int, "correct": int}).to_sql(
        "montecarlo", db, if_exists="append", index=False)
    db.commit()
    return db


def build_dashboard(db, path):
    db.row_factory = sqlite3.Row
    q = lambda sql, *a: [dict(r) for r in db.execute(sql, a)]
    runs = q("SELECT * FROM run ORDER BY id")
    for r in runs:
        rows = db.execute("SELECT t, sun_deg, error_deg, wheel0, wheel1, wheel2, wheel3 FROM sample "
                          "WHERE run_id=? ORDER BY t", (r["id"],)).fetchall()
        r["data"] = [[round(v, 4) for v in row] for row in rows]
        r["events"] = q("SELECT t, name, detail FROM event WHERE run_id=? ORDER BY t", r["id"])
    summary = q("""SELECT config, COUNT(*) AS n, 100.0*AVG(success) AS success,
                          100.0*AVG(sun_violation) AS violation
                   FROM montecarlo WHERE kind <> 'none' GROUP BY config ORDER BY success""")
    html = TEMPLATE.read_text().replace("/*DATA*/", json.dumps({"runs": runs, "summary": summary}))
    path.write_text(html)


def main():
    db = build_db(RESULTS / "telemetry.db")
    build_dashboard(db, RESULTS / "dashboard.html")
    db.close()
