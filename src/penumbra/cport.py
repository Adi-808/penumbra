# By Aditeya Natarajan.
"""Compile the C core and call it through ctypes, for checking against the Python version."""
import ctypes as ct
import importlib.util
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

C_DIR = Path(__file__).resolve().parents[2] / "c"


def compiler():
    """Prefer the bundled Zig toolchain, else a working system compiler. None if there is neither."""
    cands = []
    if importlib.util.find_spec("ziglang"):
        cands.append([sys.executable, "-m", "ziglang", "cc"])
    cands += [[c] for c in ("cc", "gcc", "clang") if shutil.which(c)]
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "t.c"
        src.write_text("int f(void){return 0;}\n")
        for c in cands:
            if subprocess.run([*c, "-c", str(src), "-o", str(Path(d) / "t.o")],
                              capture_output=True).returncode == 0:
                return c
    return None


def build(out_dir, single=False):
    cc = compiler()
    if cc is None:
        return None
    lib = Path(out_dir) / ("pen_f32.so" if single else "pen_f64.so")
    cmd = [*cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
           *(["-DPEN_FLOAT"] if single else []), str(C_DIR / "penumbra.c"), "-o", str(lib), "-lm"]
    subprocess.run(cmd, check=True, capture_output=True)
    return Core(ct.CDLL(str(lib)), ct.c_float if single else ct.c_double)


class Core:
    def __init__(self, lib, real):
        self.lib, self.real = lib, real
        self.dtype = np.float32 if real is ct.c_float else np.float64
        r = real

        class Params(ct.Structure):
            _fields_ = [("J", r * 3), ("A", r * 4 * 3), ("Jw", r), ("dt", r), ("cv", r * 4),
                        ("tc", r * 4), ("stribeck", r), ("sig_gyro", r), ("sig_bias", r),
                        ("sig_st", r), ("sig_tach", r), ("bias0", r), ("u_max", r),
                        ("wheel_max", r), ("boresight", r * 3), ("keepout", r), ("margin", r),
                        ("a_brake", r), ("gamma", r)]

        class Filter(ct.Structure):
            _fields_ = [("q", r * 4), ("w", r * 3), ("b", r * 3), ("P", r * 9 * 9), ("tach", r * 4),
                        ("have_tach", ct.c_int), ("use_gyro", ct.c_int), ("use_tracker", ct.c_int)]
        self.Params, self.Filter = Params, Filter
        assert lib.pen_sizeof_params() == ct.sizeof(Params)
        assert lib.pen_sizeof_filter() == ct.sizeof(Filter)

    def arr(self, x):
        return None if x is None else (self.real * len(x))(*[float(v) for v in x])

    def params(self, p):
        c = self.Params()
        for name, _ in self.Params._fields_:
            v = getattr(p, name)
            if name == "J":
                v = np.diag(v)
            if name == "A":
                for i in range(3):
                    for j in range(4):
                        c.A[i][j] = float(v[i, j])
            elif np.ndim(v):
                getattr(c, name)[:] = [float(a) for a in v]
            else:
                setattr(c, name, float(v))
        return c

    def filter(self, cp, q0):
        f = self.Filter()
        self.lib.pen_filter_init(ct.byref(f), ct.byref(cp), self.arr(q0))
        return f

    def filter_step(self, f, cp, gyro, tracker, tach):
        rg, rt = (self.real * 3)(), (self.real * 3)()
        used = self.lib.pen_filter_step(ct.byref(f), ct.byref(cp), self.arr(gyro), self.arr(tracker),
                                       self.arr(tach), rg, rt)
        return (np.array(rg) if used & 1 else None), (np.array(rt) if used & 2 else None)

    def window(self):
        w = ct.create_string_buffer(self.lib.pen_sizeof_window() + 16)
        self.lib.pen_window_init(w)
        return w

    def push(self, w, cp, rg, rt, u, tach, slow):
        return bool(self.lib.pen_window_push(w, ct.byref(cp), self.arr(rg), self.arr(rt), self.arr(u),
                                            self.arr(tach), int(slow)))

    def scores(self, w):
        out = (self.real * 6)()
        k = self.lib.pen_window_scores(w, out)
        return np.array(out), k

    def guard(self, cp, q, w, Om, u, sun, healthy):
        v = (self.real * 4)()
        self.lib.pen_guard(ct.byref(cp), self.arr(q), self.arr(w), self.arr(Om), self.arr(u),
                          self.arr(sun), (ct.c_int * 4)(*[int(h) for h in healthy]), v)
        return np.array(v)
