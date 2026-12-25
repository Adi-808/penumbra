# By Aditeya Natarajan.
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from penumbra import quat
from penumbra.params import Params
from penumbra.plant import Plant


def sp(q):
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


@pytest.mark.parametrize("seed", range(20))
def test_quaternions_match_scipy(seed):
    rng = np.random.default_rng(seed)
    a, b, v = quat.random(rng), quat.random(rng), rng.normal(size=3)
    assert np.allclose(quat.rotmat(a), sp(a).as_matrix())
    assert np.allclose(quat.rotmat(quat.mul(a, b)), (sp(a) * sp(b)).as_matrix())
    assert np.allclose(quat.rotmat(quat.exp(v)), Rotation.from_rotvec(v).as_matrix())
    assert quat.angle(a, b) == pytest.approx((sp(a).inv() * sp(b)).magnitude())
    assert np.allclose(quat.skew(v) @ a[1:], np.cross(v, a[1:]))


def test_small_error_recovers_small_rotation():
    q, v = quat.random(np.random.default_rng(0)), np.array([1e-3, -2e-3, 5e-4])
    assert np.allclose(quat.small_error(q, quat.mul(q, quat.exp(v))), v, atol=1e-8)
    assert np.allclose(quat.small_error(q, -quat.mul(q, quat.exp(v))), v, atol=1e-8)


def moving(rng, **kw):
    y = np.concatenate([quat.random(rng), rng.normal(size=3) * 0.03, rng.uniform(-200, 200, 4)])
    return Plant(Params(), y, **kw)


def inertial_momentum(s):
    y = s.y
    return quat.rotmat(y[:4]) @ (s.J @ y[4:7] + s.p.A @ (s.p.Jw * y[7:]))


@pytest.mark.parametrize("seed", range(5))
def test_wheels_cannot_change_total_momentum(seed):
    """With no outside torque, motors and friction are internal, so momentum must be constant."""
    rng = np.random.default_rng(seed)
    s = moving(rng)
    h0 = inertial_momentum(s)
    for _ in range(600):
        s.step(rng.uniform(-1, 1, 4) * 2e-3 * 0.3)
    assert np.linalg.norm(inertial_momentum(s) - h0) < 1e-6 * np.linalg.norm(h0)


def test_integrator_is_fourth_order():
    p = Params()
    p.tc, p.cv = np.zeros(4), np.zeros(4)
    y0 = np.concatenate([[1.0, 0, 0, 0], [0.4, -0.3, 0.5], [100.0, -50, 80, 20]])

    def end(dt):
        s = Plant(p, y0)
        for _ in range(round(8 / dt)):
            s.step(np.zeros(4), dt)
        return s.y
    ref = end(0.005)
    e1, e2 = (np.linalg.norm(end(d)[:7] - ref[:7]) for d in (0.2, 0.1))
    assert 3.6 < np.log2(e1 / e2) < 4.4


def test_wheel_speed_limit():
    s = Plant(Params(), np.concatenate([[1.0, 0, 0, 0], np.zeros(3), np.full(4, 620.0)]))
    for _ in range(100):
        s.step(np.full(4, 2e-3))
    assert np.all(np.abs(s.y[7:]) < 640)
