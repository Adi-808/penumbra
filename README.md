# Penumbra

> **Project by Aditeya Natarajan** 

**After something breaks, can a satellite still recover without pointing its camera at the sun?**

Penumbra simulates a small satellite whose sensors and reaction wheels fail mid-mission. The flight
software has to notice, work out which part failed and carry on, while a safety guard keeps the camera
out of a 30° zone around the sun.

A penumbra is the partly lit edge of a shadow. This satellite works at the edge of where it is safe to point.

![A mission with and without protection](report/figures/example.png)

## Results

360 faulted test missions, each flown with every setup. Alarm thresholds were set to the same target of
2% false alarms per mission.

| Setup | Success | Broke sun limit | Blamed the right part |
|---|:-:|:-:|:-:|
| Unprotected | 40.0% | 15.0% | – |
| Guard only | 43.1% | 10.0% | – |
| Guard + chi-square test | 66.9% | 8.3% | 70.3% |
| Guard + replay test | 89.2% | 1.9% | 92.5% |
| Guard + patient replay test | 93.6% | **0.0%** | 88.6% |
| **Guard + random forest** | **95.0%** | 0.6% | **98.3%** |
| Guard + perfect diagnosis (upper bound) | 96.7% | 0.0% | 100% |

- **A wrong diagnosis can be worse than none.** On stuck-gyro faults, the plain chi-square setup broke the
  sun limit in 45% of missions, against 18% with no diagnosis. It kept switching off the healthy sensor.
- **Every sun violation in the chi-square, replay and forest setups followed a wrong diagnosis** (39 of 39).
- **Waiting for evidence fixes this.** The patient test acts only once it is about 99.8% sure. It never broke the
  sun limit in 720 faulted missions, 360 of them flown after its design was fixed, and it needs no training data.
- **It is not fail-safe.** An optimizer searching for bad cases found a mission where the forest setup
  reached 27.9°, inside the 30° limit. The patient test survived the same search but lost one mission in a
  separate experiment, after a false wheel alarm.

## Which faults can be survived?

A fault is a race between evidence and drift. The report derives both sides and predicts the outcome before
simulating it. The prediction was right in 450 of 450 simulated gyro-drift runs.

![Predicted limits and simulated outcomes](report/figures/survival_map.png)

In the blue region the satellite is safe if it does nothing and lost if it switches off the wrong sensor.

| Question | Tool |
|---|---|
| How fast does evidence arrive? | Likelihood ratios through the linearized Kalman filter |
| How sure should it be before acting? | Expected cost, minimized with calculus |
| How soon is it in danger? | Differential equations for the drifting satellite |
| Which small turn best exposes a stuck sensor? | Eigenvectors, with a proof that the turn is optimal |
| How likely is a false alarm if the noise is misjudged? | A contour integral in the complex plane |

The full derivations, statistics and limitations are in the [report](report/).

## How it works

```
sensors ──> Kalman filter ──> controller ──> sun guard ──> wheels ──> satellite
   │              │                              ▲
   │              └── residuals ──> diagnosis ──> recovery (drop the bad part, rewind, replay)
   └──────────────────────────────────┘
```

| File | Purpose |
|---|---|
| `src/penumbra/plant.py` | Satellite and wheel dynamics (Runge-Kutta) |
| `src/penumbra/sensors.py` | Sensor models and six faults |
| `src/penumbra/mekf.py` | Nine-state extended Kalman filter that can run without its gyro or star tracker |
| `src/penumbra/control.py` | LQR pointing control and wheel allocation |
| `src/penumbra/guard.py` | Control barrier function guard with an exact projection |
| `src/penumbra/detect.py` | Chi-square and random forest diagnosis |
| `src/penumbra/sim.py` | Closed loop, replay test and recovery |
| `src/penumbra/survival.py` | Survivability mathematics: evidence, drift, diagnostic turn, false alarms |
| `src/penumbra/campaign.py` | Training, calibration, Monte Carlo, predictions and worst-case search |
| `c/` | Filter, chi-square detector and guard in portable C99 |

## Run it

Needs Python 3.11 or newer.

```bash
make setup       # create the environment
make test        # run the tests
make reproduce   # regenerate every result (about 20 minutes on 8 cores)
```

Without `make`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python scripts/reproduce.py
```

Open `results/dashboard.html` in a browser to replay missions from the SQLite telemetry log.

The C core matches the Python version to about 1e-15 rad in double precision and 1e-6 rad in single
precision. It has not been timed on hardware.

## Limitations

This is a simulation with simplified models, one fault per mission, and the same fault types in training and
testing. See the report for the full list.


Every results table comes from running the code in this repository, and `make reproduce` regenerates them.
