# By Aditeya Natarajan.
"""Quaternion helpers. Convention: scalar first, q rotates body vectors into the inertial frame."""
import math
import numpy as np


def mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def normalize(q):
    return q / math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])


def rotmat(q):
    """Body-to-inertial rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def exp(v):
    """Quaternion for a rotation vector (axis times angle)."""
    a = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    s = 0.5 - a * a / 48.0 if a < 1e-4 else math.sin(0.5 * a) / a
    return np.array([math.cos(0.5 * a), s * v[0], s * v[1], s * v[2]])


def small_error(q_from, q_to):
    """Twice the vector part of q_from^-1 * q_to, taking the short way round."""
    e = mul(conj(q_from), q_to)
    return (2.0 if e[0] >= 0 else -2.0) * e[1:]


def angle(a, b):
    """Angle in radians between two attitudes."""
    e = mul(conj(a), b)
    return 2.0 * math.atan2(math.sqrt(e[1] ** 2 + e[2] ** 2 + e[3] ** 2), abs(e[0]))


def random(rng):
    return normalize(rng.normal(size=4))


def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1],
                     a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
