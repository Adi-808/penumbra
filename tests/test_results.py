# By Aditeya Natarajan.
"""Checks on statistics, the telemetry log, and that saved results match the current code."""
import json
import numpy as np
import pandas as pd
import pytest
from penumbra import campaign
from penumbra.detect import RESULTS
from penumbra.stats import mcnemar, wilson
from penumbra.telemetry import SCHEMA


def test_wilson_known_value():
    lo, hi = wilson(8, 10)                      # standard textbook example
    assert lo == pytest.approx(0.490, abs=1e-3) and hi == pytest.approx(0.943, abs=1e-3)


def test_mcnemar_counts_and_p():
    a = [1] * 9 + [0] * 1 + [1] * 5
    b = [0] * 9 + [1] * 1 + [1] * 5
    x, y, p = mcnemar(a, b)
    assert (x, y) == (9, 1) and p == pytest.approx(2 * 11 / 1024)


def test_seed_ranges_do_not_overlap():
    span = len(campaign.KINDS) * 1000
    assert campaign.TRAIN + span < campaign.CALIB < campaign.CALIB + span < campaign.TEST


@pytest.mark.parametrize("i", [7, 1333, 2500])
def test_saved_monte_carlo_rows_reproduce(i):
    row = pd.read_csv(RESULTS / "montecarlo.csv").iloc[i]
    new = campaign._mc((row.kind, int(row.seed), row.config))
    assert new["min_sun_deg"] == pytest.approx(row.min_sun_deg, abs=0.01)
    assert new["success"] == row.success and new["correct"] == row.correct


def test_worst_cases_found_by_search_reproduce():
    from penumbra.sim import Setup, load_friction, run
    from penumbra import detect
    for name, r in json.loads((RESULTS / "search.json").read_text()).items():
        kind, hostile, diag = campaign.SEARCHES[name]
        m, f = campaign.decode(np.array(r["x"]), kind)
        d = "none" if diag == "none" else detect.load(diag)
        got = run(m, f, Setup(True, d, hostile), seed=5, fric=load_friction()).min_sun_angle
        assert np.degrees(got) == pytest.approx(r["worst_deg"], abs=0.01), name


def test_database_schema_accepts_a_run():
    import sqlite3
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.execute("INSERT INTO run VALUES (1,'none',0,'x',0,90,0,1,'')")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO run VALUES (1,'none',0,'x',0,90,0,1,'')")
