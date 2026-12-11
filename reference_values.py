"""
High-precision reference values used to assess the accuracy of all methods.

  conv2(k, lam, s)  : F_S(s) and 1 - F_S(s) for L = 2, from the one-dimensional
                      convolution integral (mpmath tanh-sinh quadrature)
  conv3(k, lam, s)  : the same for L = 3, from the two-dimensional (nested) integral
  hypoexp(lam, s)   : exact CDF and CCDF of a sum of exponential variates with
                      distinct scales (k = 1), by partial fractions

The constants below were obtained with these functions; running
    python reference_values.py
recomputes every one of them and checks the stored digits (about 2 min).
Requires mpmath.
"""
import time

import mpmath as mp

# ---------------------------------------------------------------------------
# Stored reference values: (threshold, "F" or "S", value), "S" = 1 - F
# ---------------------------------------------------------------------------
CASE_A = dict(k=(2.37, 4.81), lam=(1.0, 1.5), points=[
    (0.5, "F", 3.3447806263383692e-05),
    (2.5, "F", 0.68446939772418616),
    (4.5, "S", 1.4116185086186677e-05),
    (5.5, "S", 5.0819699298306557e-10),     # used in Table II only
    (6.5, "S", 2.8097144336348332e-16),
    (7.5, "S", 1.5222182227801185e-24),
])
CASE_B = dict(k=(1.3, 2.37, 4.81), lam=(1.0, 0.8, 1.5), points=[
    (0.3, "F", 2.2312157695488764e-08),
    (3.0, "F", 0.55139712641257637),
    (7.0, "S", 0.0005572633298987627),
    (8.5, "S", 2.2813486485826924e-05),
])
CASE_C = dict(k=(0.87, 0.81), lam=(1.0, 1.5), points=[
    (1e-7, "F", 7.3173482813803449e-13),
    (0.008, "F", 1.2500806396111118e-04),
    (2.0, "F", 0.48301448801352618),
    (48.0, "S", 9.4629836148263126e-08),
    (200.0, "S", 1.8361527329838005e-23),
])


def _m(x):
    return mp.mpf(repr(float(x)))


def conv2(k, lam, s, dps=40):
    """(F_S(s), 1 - F_S(s)) for two Weibull summands, as mpf numbers."""
    with mp.workdps(dps):
        k1, k2 = _m(k[0]), _m(k[1])
        l1, l2 = _m(lam[0]), _m(lam[1])
        s = _m(s)

        def f1(x):
            return (k1 / l1) * (x / l1) ** (k1 - 1) * mp.exp(-(x / l1) ** k1)

        pts = [0, s / 8, s / 2, 7 * s / 8, s]
        F = mp.quad(lambda x: f1(x) * (-mp.expm1(-((s - x) / l2) ** k2)), pts)
        S = mp.exp(-(s / l1) ** k1) + mp.quad(lambda x: f1(x) * mp.exp(-((s - x) / l2) ** k2), pts)
        return +F, +S


def conv3(k, lam, s, which, dps=20):
    """F_S(s) (which = "F") or 1 - F_S(s) (which = "S") for three Weibull summands."""
    with mp.workdps(dps):
        k1, k2, k3 = (_m(v) for v in k)
        l1, l2, l3 = (_m(v) for v in lam)
        s = _m(s)

        def dens(x, kk, ll):
            return (kk / ll) * (x / ll) ** (kk - 1) * mp.exp(-(x / ll) ** kk)

        def F23(y):
            if y <= 0:
                return mp.mpf(0)
            return mp.quad(lambda u: dens(u, k2, l2) * (-mp.expm1(-((y - u) / l3) ** k3)), [0, y / 2, y])

        def S23(y):
            if y <= 0:
                return mp.mpf(1)
            return mp.exp(-(y / l2) ** k2) + mp.quad(
                lambda u: dens(u, k2, l2) * mp.exp(-((y - u) / l3) ** k3), [0, y / 2, y])

        pts = [0, s / 64, s / 8, s / 2, 7 * s / 8, s]
        if which == "F":
            return mp.quad(lambda x: dens(x, k1, l1) * F23(s - x), pts)
        return mp.exp(-(s / l1) ** k1) + mp.quad(lambda x: dens(x, k1, l1) * S23(s - x), pts)


def hypoexp(lam, s, dps=120):
    """(F_S(s), 1 - F_S(s)) for a sum of exponential variates with distinct means lam."""
    with mp.workdps(dps):
        r = [1 / _m(v) for v in lam]
        s = _m(s)
        S = mp.mpf(0)
        for i, ri in enumerate(r):
            c = mp.mpf(1)
            for j, rj in enumerate(r):
                if j != i:
                    c *= rj / (rj - ri)
            S += c * mp.exp(-ri * s)
        return 1 - S, +S


def check_all():
    worst = 0.0
    for name, case in (("A", CASE_A), ("B", CASE_B), ("C", CASE_C)):
        for s, fn, stored in case["points"]:
            t0 = time.perf_counter()
            if len(case["k"]) == 2:
                F, S = conv2(case["k"], case["lam"], s)
                v = F if fn == "F" else S
            else:
                v = conv3(case["k"], case["lam"], s, fn)
            e = abs(float(v) / stored - 1)
            worst = max(worst, e)
            print("Case %s  %s(%g) = %s   stored value agrees to %.0e   (%.1f s)"
                  % (name, "F" if fn == "F" else "1-F", s, mp.nstr(v, 17), max(e, 1e-17),
                     time.perf_counter() - t0), flush=True)
    print("largest relative difference from the stored values: %.1e" % worst)


if __name__ == "__main__":
    check_all()
