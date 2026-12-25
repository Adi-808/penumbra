# By Aditeya Natarajan.
"""Run the C core and the Python version side by side on the same closed-loop data."""
import numpy as np
import pytest
from penumbra import cport, quat
from penumbra.control import Controller
from penumbra.detect import Window
from penumbra.guard import Guard
from penumbra.mekf import Mekf
from penumbra.params import Params, DEG
from penumbra.plant import Plant
from penumbra.sensors import Fault, Sensors


@pytest.fixture(scope="module", params=[False, True], ids=["double", "single"])
def core(request, tmp_path_factory):
    c = cport.build(tmp_path_factory.mktemp("c"), single=request.param)
    if c is None:
        pytest.skip("no working C compiler")
    return c


@pytest.mark.parametrize("kind", ["none", "tracker_offset", "wheel_loss"])
def test_side_by_side(core, kind):
    p, rng = Params(), np.random.default_rng(11)
    double = core.dtype is np.float64
    q0 = quat.random(rng)
    sun = quat.rotmat(q0) @ np.array([np.sin(0.7), 0, np.cos(0.7)])       # 40 degrees off the camera
    plant = Plant(p, np.concatenate([q0, np.zeros(3), rng.uniform(-80, 80, 4)]))
    sens = Sensors(p, Fault(kind, 30.0, 0.03 if kind != "wheel_loss" else 0.0, 1), rng)
    ctl, grd = Controller(p, hostile=True), Guard(p)
    f, win, cp = Mekf(p, q0), Window(p, p.cv, p.tc), core.params(p)
    cf, cw, u = core.filter(cp, q0), core.window(), np.zeros(4)
    healthy, guarded = [1, 1, 1, 1], 0
    dq = dw = ds = dv = 0.0
    for k in range(600):
        slow = k % p.slow == 0
        z = sens.read(k * p.dt, plant.y, slow)
        rg, rt = f.step(*z)
        crg, crt = core.filter_step(cf, cp, *z)
        ready = win.push(rg, rt, u, z[2], slow)
        assert ready == core.push(cw, cp, crg, crt, u, z[2], slow)
        dq = max(dq, quat.angle(f.q, np.array(cf.q, float)))
        dw = max(dw, np.abs(f.w - np.array(cf.w)).max())
        if ready:
            s, (cs, best) = win.channel_scores(), core.scores(cw)
            ds = max(ds, np.max(np.abs(s - cs) / np.maximum(1, np.abs(s))))
            assert not double or best == int(np.argmax(s))
        want = ctl.command(f.q, f.w, z[2], q0, sun)
        u, changed, _ = grd.filter(f.q, f.w, z[2], want, sun)
        dv = max(dv, np.abs(u - core.guard(cp, f.q, f.w, z[2], want, sun, healthy)).max() / p.u_max)
        guarded += changed
        if kind == "wheel_loss" and k == 300:
            plant.eff[1] = 0
            healthy[1] = 0
            grd.healthy = np.array(healthy, bool)
            ctl.set_wheels(grd.healthy)
        plant.step(u)
    assert guarded > 20                                                    # the guard really was used
    print(f"\n{kind} {'double' if double else 'single'}: attitude {dq:.1e} rad, rate {dw:.1e}, "
          f"score {ds:.1e}, command {dv:.1e}")
    if double:
        assert dq < 1e-11 and dw < 1e-12 and ds < 1e-8 and dv < 1e-9
    else:
        assert dq < 0.005 * DEG and dw < 1e-4 and ds < 0.05 and dv < 0.02
