"""
Reproduces the comparisons of Section IV of the letter:
  (0) checks of the competitor implementations against exact values and published figures
  (1) Table II   - relative error of available methods, Case A
  (2) precision floors of the chain, the trapezoidal rule and the Gil-Pelaez inversion
  (3) Gil-Pelaez inversion and chain for sums of 4 and 12 exponential variates and
      for L = 3 with a shape below one
  (4) Table III  - series of Almeida Garcia et al. (2021) and chain, i.i.d. case,
      and the settings of Figs. 3-5 of that letter
  (5) cost of the series of Almeida Garcia et al. (2026) in the V2V example of Section V
Usage: python compare_methods.py      (about 10 min; prints all results)
Requires NumPy, SciPy and mpmath; weibull_sum_chain.py, competitors.py and
reference_values.py in the same folder.
"""
import pathlib
import sys
import time
from math import gamma

import mpmath as mp
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import competitors as cp  # noqa: E402
import reference_values as rv  # noqa: E402
from weibull_sum_chain import wsum  # noqa: E402

KA, LA = rv.CASE_A["k"], rv.CASE_A["lam"]
PTS_A = [p for p in rv.CASE_A["points"] if p[0] <= 6.5]      # Table II columns
REF_A = np.array([p[2] for p in PTS_A])
IS_F_A = np.array([p[1] == "F" for p in PTS_A])
COLS_A = "F(0.5)  F(2.5)  1-F(4.5)  1-F(5.5)  1-F(6.5)"


def rel(v, r):
    return abs(float(v) / float(r) - 1)


def fmt(e):
    return "%8.1e" % e if np.isfinite(e) else "     n/a"


def heading(text):
    print("\n" + "=" * 78 + "\n" + text + "\n" + "=" * 78, flush=True)


# ---------------------------------------------------------------------------
# (0) Checks of the implementations
# ---------------------------------------------------------------------------
def checks():
    heading("(0) Checks of the competitor implementations")
    lam4 = (0.5, 0.8, 1.2, 2.0)
    for s in (0.05, 1.0, 8.0):
        v = cp.series_2026_cdf((1.0,) * 4, lam4, s, dps=60, stop_tol=mp.mpf(10) ** -57)[-1][1]
        e = float(abs(v / rv.hypoexp(lam4, s)[0] - 1))
        print("series 2026, exponential L=4, F(%g): rel. difference from exact %.0e" % (s, max(e, 1e-60)))
    for s in (0.5, 2.0):
        v = cp.series_2026_cdf((2.0, 3.0), (1.0, 1.5), s, dps=60, stop_tol=mp.mpf(10) ** -57)[-1][1]
        e = float(abs(v / rv.conv2((2.0, 3.0), (1.0, 1.5), s)[0] - 1))
        print("series 2026, k=(2,3), F(%g): rel. difference from 40-digit quadrature %.0e" % (s, max(e, 1e-40)))
    for k, lam, N, z in [(1.5, 0.5, 4, 2.0), (0.4, 0.5, 4, 3.0), (2.0, 1.0, 3, 5.0)]:
        a = cp.series_2021_cdf(k, lam, N, z, dps=50)
        b = cp.series_2026_cdf((k,) * N, (lam,) * N, z, dps=50, stop_tol=mp.mpf(10) ** -45)[-1][1]
        print("series 2021 eq. (16) vs series 2026, k=%g lam=%g N=%d z=%g: agree to %s digits"
              % (k, lam, N, z, mp.nstr(-mp.log10(abs(a / b - 1) + mp.mpf(10) ** -50), 3)))
    print("Laguerre series (N = 50), setting of Yilmaz and Alouini (2009), Fig. 3 "
          "(Omega_l = 1, xi_l = l):  series | chain")
    for L in (2, 3, 4):
        xis = tuple(float(v) for v in range(1, L + 1))
        lam = [1.0 / gamma(1 + 1 / x) for x in xis]
        rs = [1.0, 2.0, 3.0, 4.0, 6.0]
        ch = wsum(xis, lam, smax=10.0, d=4000, s=rs)["cdf"]
        ys = [float(cp.laguerre_cdf(xis, (1.0,) * L, r, 50, dps=60)) for r in rs]
        print("  L=%d: " % L + "  ".join("r=%g: %.4f | %.4f" % (r, y, c) for r, y, c in zip(rs, ys, ch)))


# ---------------------------------------------------------------------------
# (1) Table II
# ---------------------------------------------------------------------------
def table2():
    heading("(1) Table II: relative error of available methods, Case A, k = (2.37, 4.81), "
            "lambda = (1, 1.5)\ncolumns: " + COLS_A)

    # Series of the 2026 framework (theta = 0.01)
    print("Series [2026] (theta = %s)" % cp.common_theta(KA)[0])
    for s, dps, cps in [(0.5, 16, [400, 800, 1600, 3200]), (2.5, 40, [5000, 10000, 15000, 20000, 30000])]:
        ref = REF_A[[p[0] for p in PTS_A].index(s)]
        for n, v, mt, t in cp.series_2026_cdf(KA, LA, s, dps=dps, checkpoints=cps):
            print("  F(%g), %d digits, %6d terms: rel. error %8.1e  (largest term %s, %.1f s)"
                  % (s, dps, n, rel(v, ref), mp.nstr(mt, 3), t))
    for s, dps, cps in [(4.5, 80, [40000, 60000, 80000, 100000]),
                        (6.5, 120, [80000, 120000, 160000, 200000])]:
        ref = REF_A[[p[0] for p in PTS_A].index(s)]
        for n, v, mt, t in cp.series_2026_cdf(KA, LA, s, dps=dps, checkpoints=cps):
            with mp.workdps(dps):
                sf = 1 - v
            print("  1-F(%g), %d digits, %6d terms: %s (exact %.3e; largest term %s, %.1f s)"
                  % (s, dps, n, mp.nstr(sf, 4), ref, mp.nstr(mt, 3), t))

    # Leipnik and Pearce (2004)
    print("Double power series [Leipnik and Pearce, eq. (5.1)], 200 digits")
    for N in (600,):
        t0 = time.perf_counter()
        out = []
        for s, fn, ref in PTS_A[:4]:
            v, mt = cp.leipnik_cdf(KA, LA, s, N, dps=200)
            with mp.workdps(200):
                val = v if fn == "F" else 1 - v
            out.append((rel(val, ref), mt))
        print("  %d^2 terms (%.0f s): rel. errors %s | largest terms %s"
              % (N, time.perf_counter() - t0, " ".join(fmt(e) for e, _ in out),
                 " ".join(mp.nstr(m, 2) for _, m in out)), flush=True)

    # Yilmaz and Alouini (2009)
    Om = tuple(l * gamma(1 + 1 / k) for k, l in zip(KA, LA))          # means of the summands
    print("Laguerre series [Yilmaz and Alouini, Corollary III], Omega = (%.6f, %.6f)" % Om)
    for N in (200, 400):
        t0 = time.perf_counter()
        vals = []
        for s, fn, ref in PTS_A[:4]:
            F = cp.laguerre_cdf(KA, Om, s, N, dps=80)
            with mp.workdps(80):
                v = F if fn == "F" else 1 - F
            vals.append("neg." if v < 0 else "%.1e" % rel(v, ref))
        print("  N=%d (%.0f s): %s" % (N, time.perf_counter() - t0, "  ".join("%8s" % v for v in vals)), flush=True)

    # Gil-Pelaez
    T = 300.0
    cf = cp.weibull_sum_cf(KA, LA, T)
    t0 = time.perf_counter()
    errs, abss = [], []
    for s, fn, ref in PTS_A:
        F = cp.gil_pelaez_cdf(cf, s, T)
        v = F if fn == "F" else 1 - F
        errs.append(rel(v, ref))
        abss.append(abs(v - ref))
    print("Gil-Pelaez, t truncated at %g (%.0f s): %s" % (T, time.perf_counter() - t0, " ".join(fmt(e) for e in errs)))
    print("  absolute errors:                    %s" % " ".join(fmt(e) for e in abss))

    # Trapezoidal
    m = 10**4
    errs = []
    for s, fn, ref in PTS_A:
        F = cp.trapezoidal_cdf(KA, LA, s, m)
        errs.append(rel(F if fn == "F" else 1 - F, ref))
    print("Trapezoidal, m = 1e4:                 %s" % " ".join(fmt(e) for e in errs))
    v = 1 - cp.trapezoidal_cdf(KA, LA, 7.5, m)
    print("  trapezoidal 1-F(7.5) = %.1e (exact %.2e)" % (v, rv.CASE_A["points"][-1][2]))

    # Markov chain
    t0 = time.perf_counter()
    r = wsum(KA, LA, smax=8.0, d=3200, s=[p[0] for p in PTS_A])
    v = np.where(IS_F_A, r["cdf"], r["sf"])
    print("Markov chain, d = 3200 (%.2f s):     %s" % (time.perf_counter() - t0,
                                                   " ".join(fmt(e) for e in np.abs(v / REF_A - 1))))


# ---------------------------------------------------------------------------
# (2) Precision floors
# ---------------------------------------------------------------------------
def floors():
    heading("(2) Precision floors, Case A; columns: " + COLS_A)
    s = [p[0] for p in PTS_A]
    print("Markov chain (d | time | rel. errors)")
    for d in (3200, 6400, 12800, 25600, 51200):
        t0 = time.perf_counter()
        r = wsum(KA, LA, smax=8.0, d=d, s=s)
        t = time.perf_counter() - t0
        v = np.where(IS_F_A, r["cdf"], r["sf"])
        print("  %7d | %6.2f s | %s" % (d, t, " ".join(fmt(e) for e in np.abs(v / REF_A - 1))), flush=True)
    print("Trapezoidal (m | time | rel. errors)")
    for m in (10**4, 10**5, 10**6, 10**7):
        t0 = time.perf_counter()
        v = np.array([cp.trapezoidal_cdf(KA, LA, x, m) for x in s])
        t = time.perf_counter() - t0
        v = np.where(IS_F_A, v, 1 - v)
        print("  %7.0e | %6.2f s | %s" % (m, t, " ".join(fmt(e) for e in np.abs(v / REF_A - 1))), flush=True)
    print("Gil-Pelaez (truncation t | time | rel. errors)")
    for T in (100.0, 200.0, 400.0):
        t0 = time.perf_counter()
        cf = cp.weibull_sum_cf(KA, LA, T)
        v = np.array([cp.gil_pelaez_cdf(cf, x, T) for x in s])
        t = time.perf_counter() - t0
        v = np.where(IS_F_A, v, 1 - v)
        print("  %7g | %6.2f s | %s" % (T, t, " ".join(fmt(e) for e in np.abs(v / REF_A - 1))), flush=True)


# ---------------------------------------------------------------------------
# (3) Gil-Pelaez and chain with exact references
# ---------------------------------------------------------------------------
def exponential_and_shape_below_one():
    heading("(3) Gil-Pelaez inversion and Markov chain: sums of exponential variates (exact "
            "references)\n    and L = 3 with a shape below one")
    worst_chain = 0.0
    for lam, pts in [((0.5, 0.8, 1.2, 2.0), [(0.5, "F"), (0.05, "F"), (0.005, "F"),
                                            (8, "S"), (30, "S"), (60, "S")]),
                     ((0.2, 1.0, 0.5, 1.5, 0.3, 0.8, 1.2, 0.4, 1.1, 0.6, 1.4, 0.9),
                      [(3, "F"), (1, "F"), (0.3, "F"), (25, "S"), (50, "S"), (80, "S")])]:
        L = len(lam)
        cf = lambda t, lam=lam: np.prod([1 / (1 - 1j * t * l) for l in lam], axis=0)  # noqa: E731
        print("L = %d exponential summands, means %s" % (L, lam))
        for s, fn in pts:
            F, S = rv.hypoexp(lam, s)
            ref = F if fn == "F" else S
            r = wsum((1.0,) * L, lam, smax=s, d=4096, s=[s])
            ch = r["cdf"][0] if fn == "F" else r["sf"][0]
            g = cp.gil_pelaez_cdf(cf, s, 2000.0)
            g = g if fn == "F" else 1 - g
            worst_chain = max(worst_chain, rel(ch, ref))
            print("  %-3s(%g) = %.2e | Gil-Pelaez %8.1e | chain (d = 4096) %8.1e"
                  % (fn if fn == "F" else "1-F", s, float(ref), rel(g, ref), rel(ch, ref)), flush=True)
    print("largest relative error of the chain in these tests: %.1e" % worst_chain)

    kB, lB = (0.8, 2.37, 4.81), (1.0, 0.8, 1.5)
    T = 300.0
    cf = cp.weibull_sum_cf(kB, lB, T)
    print("L = 3, k = %s, lambda = %s (reference: nested quadrature, 20 digits)" % (kB, lB))
    for s, fn in [(0.4, "F"), (0.05, "F"), (0.01, "F"), (20, "S"), (80, "S")]:
        ref = rv.conv3(kB, lB, s, fn)
        r = wsum(kB, lB, smax=s, d=4096, s=[s])
        ch = r["cdf"][0] if fn == "F" else r["sf"][0]
        g = cp.gil_pelaez_cdf(cf, s, T)
        g = g if fn == "F" else 1 - g
        print("  %-3s(%g) = %.2e | Gil-Pelaez %8.1e | chain (d = 4096) %8.1e"
              % (fn if fn == "F" else "1-F", s, float(ref), rel(g, ref), rel(ch, ref)), flush=True)


# ---------------------------------------------------------------------------
# (4) Table III and Figs. 3-5 of Almeida Garcia et al. (2021)
# ---------------------------------------------------------------------------
def table3():
    heading("(4) Table III: series of Almeida Garcia et al. (2021) and chain, L = 4, k = 1.5, lambda = 0.5")
    print("  quantity |   value   | series, double: rel. err. | extended: digits (terms) | chain rel. err.")
    for z, fn in [(0.03, "F"), (0.2, "F"), (4.0, "S"), (5.0, "S"), (7.0, "S")]:
        val, dps, n = cp.series_2021_converged(1.5, 0.5, 4, z, which=fn)
        dbl = cp.series_2021_double(1.5, 0.5, 4, z)
        dbl = dbl if fn == "F" else 1 - dbl
        r = wsum((1.5,) * 4, (0.5,) * 4, smax=z, d=4000, s=[z])
        ch = r["cdf"][0] if fn == "F" else r["sf"][0]
        print("  %-8s | %.2e | %10.1e               | %4d (%d)                 | %.1e"
              % (("F(%g)" if fn == "F" else "1-F(%g)") % z, float(val), rel(dbl, val), dps, n, rel(ch, val)),
              flush=True)

    print("\nFig. 3 of the 2021 letter (k = 1.5, lambda = 0.5, N = 2..10, z = 1..7):")
    zs = np.arange(1.0, 7.01, 1.0)
    worst_chain, worst_dbl = 0.0, {z: 0.0 for z in zs}
    for N in range(2, 11):
        ch = wsum((1.5,) * N, (0.5,) * N, smax=7.0, d=2800, s=zs)["cdf"]
        for j, z in enumerate(zs):
            ref = float(cp.series_2021_converged(1.5, 0.5, N, z, rel=1e-12, dps0=20)[0])
            worst_chain = max(worst_chain, abs(ch[j] - ref))
            worst_dbl[z] = max(worst_dbl[z], abs(cp.series_2021_double(1.5, 0.5, N, z) - ref))
    print("  max |chain - exact| = %.1e" % worst_chain)
    print("  max |double-precision series - exact|, by z: "
          + ", ".join("z=%g: %.1e" % (z, e) for z, e in worst_dbl.items()))

    print("Fig. 4 of the 2021 letter (N = 4, lambda = 0.5, k = 0.4..2.0, z = 1..6):")
    zs4 = np.arange(1.0, 6.01, 1.0)
    worst = 0.0
    for k in (0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0):
        ch = wsum((k,) * 4, (0.5,) * 4, smax=6.0, d=4800, s=zs4)["cdf"]
        for j, z in enumerate(zs4):
            ref = float(cp.series_2021_converged(k, 0.5, 4, z, rel=1e-12, dps0=20)[0])
            worst = max(worst, abs(ch[j] - ref))
    print("  max |chain - exact| = %.1e" % worst)

    print("Fig. 5 of the 2021 letter (lambda = 1, z = 5; reference series converged to 1e-14):")
    print("   k  N |   F(5)   | series, double | chain, d = 4000")
    for k in (0.1, 0.5, 1.0, 1.5, 2.0):
        for N in (2, 4, 6):
            ref = cp.series_2021_converged(k, 1.0, N, 5.0, rel=1e-14)[0]
            dbl = cp.series_2021_double(k, 1.0, N, 5.0)
            ch = wsum((k,) * N, (1.0,) * N, smax=5.0, d=4000, s=[5.0])["cdf"][0]
            print("  %.1f %d | %.6f | %14.1e | %.1e" % (k, N, float(ref), rel(dbl, ref), rel(ch, ref)))


# ---------------------------------------------------------------------------
# (5) Series of the 2026 framework in the V2V example
# ---------------------------------------------------------------------------
def v2v_series():
    heading("(5) Series of Almeida Garcia et al. (2026), V2V example of Section V")
    beta = np.array([3.19, 1.61, 1.63, 1.73])
    energy = np.array([0.88, 0.08, 0.03, 0.01])
    kP = tuple(float(v) for v in np.round(beta / 2, 3))
    lP = tuple(float(e / gamma(1 + 2 / b)) for e, b in zip(energy, beta))
    print("power shapes %s, theta = %s" % (kP, cp.common_theta(kP)[0]))
    ch = wsum(kP, lP, smax=1.0, d=20000, s=[0.1])["cdf"][0]
    print("outage at 10 dB, F(0.1): chain %.7e" % ch)
    for n, v, mt, t in cp.series_2026_cdf(kP, lP, 0.1, dps=60, checkpoints=[2000, 4000, 8000, 12000]):
        print("  series, %5d terms: %s (rel. difference from chain %.1e; largest term %s, %.1f s)"
              % (n, mp.nstr(v, 10), rel(v, ch), mp.nstr(mt, 3), t))
    ch = wsum(kP, lP, smax=12.0, d=60000, s=[1.0])["sf"][0]
    print("exceedance at the mean power, 1-F(1): chain %.7e" % ch)
    for n, v, mt, t in cp.series_2026_cdf(kP, lP, 1.0, dps=80, checkpoints=[10000, 20000, 30000, 40000]):
        with mp.workdps(80):
            sf = 1 - v
        print("  series, %5d terms: 1-F = %s (largest term %s, %.1f s)" % (n, mp.nstr(sf, 10), mp.nstr(mt, 3), t))


def main():
    t0 = time.perf_counter()
    checks()
    table2()
    floors()
    exponential_and_shape_below_one()
    table3()
    v2v_series()
    print("\ntotal time: %.0f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
