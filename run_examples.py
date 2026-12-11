"""
Reproduces the results of the letter obtained with the Markov chain:
  (1) Table I  - validation, Cases A, B and C
  (2) properties of the chain stated in Sections III and IV: order of convergence
      and effect of the extrapolation (Case C), rounding error (Case A), and the
      coupling bound F(s - Delta) <= chain <= F(s + Delta)
  (3) the 12-summand timing example
  (4) Case B with a common shape parameter (Section IV)
  (5) Fig. 1   - vehicle-to-vehicle channel (outage and exceedance), with a
                 Monte Carlo check, and the average BER and ergodic capacity checks
                 of Section V
Usage: python run_examples.py   (about 3 to 6 min; weibull_sum_chain.py and
reference_values.py in the same folder)
Writes v2v_outage.csv, v2v_exceedance.csv and fig_aplicacao.pdf to the current folder.
Requires NumPy, SciPy, mpmath and Matplotlib. The comparisons with other methods
(Tables II and III) are in compare_methods.py.
"""
import pathlib
import sys
import time
from math import gamma

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import reference_values as rv  # noqa: E402
from weibull_sum_chain import chain_once, wsum  # noqa: E402


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def report(s, is_cdf, value, ref):
    print("  %10s  %3s  %11.4e  rel. error %.1e"
          % ("%g" % s, "F" if is_cdf else "1-F", value, abs(value / ref - 1)))


# ---------------------------------------------------------------------------
# (1) Table I. Reference values: 20- to 40-digit numerical integration of the
# convolution integral (mpmath, tanh-sinh quadrature).
# ---------------------------------------------------------------------------
def table1():
    times = {}
    print("Case A: k = (2.37, 4.81), lambda = (1, 1.5)")
    pA = [p for p in rv.CASE_A["points"] if p[0] != 5.5]
    sA = [p[0] for p in pA]
    refA = [p[2] for p in pA]
    isF = [p[1] == "F" for p in pA]
    r, times["A"] = timed(wsum, (2.37, 4.81), (1, 1.5), smax=8, d=3200, s=sA)
    for i, s in enumerate(sA):
        report(s, isF[i], r["cdf"][i] if isF[i] else r["sf"][i], refA[i])
    print("  time: %.2f s\n" % times["A"])

    print("Case B: k = (1.3, 2.37, 4.81), lambda = (1, 0.8, 1.5)")
    sB = [p[0] for p in rv.CASE_B["points"]]
    refB = [p[2] for p in rv.CASE_B["points"]]
    isF = [p[1] == "F" for p in rv.CASE_B["points"]]
    r, times["B"] = timed(wsum, (1.3, 2.37, 4.81), (1, 0.8, 1.5), smax=14, d=11200, s=sB)
    for i, s in enumerate(sB):
        report(s, isF[i], r["cdf"][i] if isF[i] else r["sf"][i], refB[i])
    print("  time: %.2f s\n" % times["B"])

    print("Case C: k = (0.87, 0.81), lambda = (1, 1.5)  (shapes below one)")
    # lower tail: separate runs with smax = s and d = 8192; upper tail: w = 1/256
    kC, lC = (0.87, 0.81), (1, 1.5)
    t0 = time.perf_counter()
    r1 = wsum(kC, lC, smax=1e-7, d=8192, s=[1e-7])
    r2 = wsum(kC, lC, smax=0.008, d=8192, s=[0.008])
    ru = wsum(kC, lC, smax=201, d=51456, s=[2, 48, 200])
    times["C"] = time.perf_counter() - t0
    refC = [p[2] for p in rv.CASE_C["points"]]
    report(1e-7, True, r1["cdf"][0], refC[0])
    report(0.008, True, r2["cdf"][0], refC[1])
    report(2, True, ru["cdf"][0], refC[2])
    report(48, False, ru["sf"][1], refC[3])
    report(200, False, ru["sf"][2], refC[4])
    print("  time: %.2f s\n" % times["C"])
    return times


# ---------------------------------------------------------------------------
# (2) Properties of the chain (Sections III and IV)
# ---------------------------------------------------------------------------
def _grid(f, last):
    return np.cumsum(f), np.concatenate((np.cumsum(f[::-1])[::-1][1:], [0.0])) + last


def _chain_dtype(k, lam, smax, d, dtype):
    """chain_once in a given floating-point type (used for the rounding check)."""
    one = dtype(1)
    w = dtype(smax) / d

    def H(x, kk, ll):
        return (np.maximum(x, 0 * one) / dtype(ll)) ** dtype(kk)

    def iprob(a, width, kk, ll):          # same algebra as interval_prob
        ha = H(a, kk, ll)
        pos = a > 0
        ratio = np.where(pos, width / np.where(pos, a, one), 0 * one)
        D = np.where(pos, ha * np.expm1(dtype(kk) * np.log1p(ratio)), H(width, kk, ll))
        return np.exp(-ha) * (-np.expm1(-D))

    e = np.arange(d, dtype=dtype) * w
    f = iprob(e, w, k[0], lam[0])
    last = np.exp(-H(dtype(smax), k[0], lam[0]))
    mid = (np.arange(d + 1, dtype=dtype) + one / 2) * w
    for kk, ll in zip(k[1:], lam[1:]):
        g = np.concatenate((iprob(np.zeros(1, dtype), mid[:1], kk, ll), iprob(mid[:d - 1], w, kk, ll)))
        last = last + np.sum(f * np.exp(-H(mid[d - 1::-1], kk, ll)))
        f = np.convolve(f, g)[:d]
    return _grid(f, last)


def _slack(p):
    """Rounding allowance: absolute 1e-15 near one, relative 4e-16 elsewhere."""
    return 1e-15 if p > 0.5 else 4e-16 * p


def chain_properties():
    print("Order of convergence, Case C (k = (0.87, 0.81)), s_max = 64, thresholds 2, 16, 48")
    kC, lC = rv.CASE_C["k"], rv.CASE_C["lam"]
    thr = np.array([2.0, 16.0, 48.0])
    isF = np.array([True, False, False])
    ref = np.array([float(v[0] if f else v[1]) for v, f in zip((rv.conv2(kC, lC, x) for x in thr), isF)])
    prev = None
    for d in (1024, 2048, 4096, 8192):
        f, last, w = chain_once(kC, lC, 64.0, d)
        c, sv = _grid(f, last)
        j = np.rint(thr / w).astype(int) - 1
        v = np.where(isF, c[j], sv[j])
        err = np.abs(v / ref - 1)
        line = "  w = 1/%-4d raw rel. errors %s" % (d // 64, " ".join("%.1e" % e for e in err))
        if prev is not None:
            rich = np.abs((4 * v - prev[0]) / 3 / ref - 1)
            line += " | ratio to w*2: %s | after extrapolation %s (reduction %s)" % (
                " ".join("%.2f" % r for r in prev[1] / err), " ".join("%.1e" % e for e in rich),
                " ".join("%.0f" % r for r in err / rich))
        print(line)
        prev = (v, err)

    print("Rounding error, Case A, d = 3200: float64 chain vs extended precision (long double)")
    kA, lA = rv.CASE_A["k"], rv.CASE_A["lam"]
    c64, s64 = _chain_dtype(kA, lA, 8.0, 3200, np.float64)
    cld, sld = _chain_dtype(kA, lA, 8.0, 3200, np.longdouble)
    if np.finfo(np.longdouble).eps < np.finfo(np.float64).eps:
        dc = np.abs(c64 / cld - 1)[c64 > 1e-290]
        ds = np.abs(s64 / sld - 1)[s64 > 1e-290]
        print("  largest relative difference over the grid: F %.1e, 1-F %.1e" % (dc.max(), ds.max()))
    else:
        print("  long double is not wider than double on this platform; check skipped")

    print("Coupling bound F(s - Delta) <= chain(s) <= F(s + Delta), Delta = (L-1) w / 2, raw chain")
    for name, case, smax, d, thr in (("A", rv.CASE_A, 8.0, 400, [0.5, 2.5, 4.5, 6.5]),
                                     ("C", rv.CASE_C, 64.0, 1024, [2.0, 16.0, 48.0])):
        f, last, w = chain_once(case["k"], case["lam"], smax, d)
        c, sv = _grid(f, last)
        delta = (len(case["k"]) - 1) * w / 2
        ok = []
        for x in thr:
            j = int(round(x / w)) - 1
            Flo, Shi = (float(v) for v in rv.conv2(case["k"], case["lam"], x - delta))
            Fhi, Slo = (float(v) for v in rv.conv2(case["k"], case["lam"], x + delta))
            ok.append(bool(Flo - _slack(Flo) <= c[j] <= Fhi + _slack(Fhi)
                           and Slo - _slack(Slo) <= sv[j] <= Shi + _slack(Shi)))
        print("  Case %s, w = %g: bounds hold for F and 1-F at s = %s: %s" % (name, w, thr, ok))
    print("  (allowance for rounding: 1e-15 where the probability exceeds 1/2, 4e-16 relative elsewhere)")
    print()

# ---------------------------------------------------------------------------
# (3) Twelve summands
# ---------------------------------------------------------------------------
def twelve():
    k12 = (0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0, 3.5)
    l12 = (0.2, 1.0, 0.5, 1.5, 0.3, 0.8, 1.2, 0.4, 1.0, 0.6, 1.4, 0.9)
    s12 = [2, 3, 15, 20, 25]
    r, t = timed(wsum, k12, l12, smax=40, d=16000, s=s12)
    r2 = wsum(k12, l12, smax=40, d=32000, s=s12)
    print("Twelve summands (d = 16000):")
    for i, s in enumerate(s12):
        print("  s = %4g   F = %.7e   1-F = %.7e" % (s, r["cdf"][i], r["sf"][i]))
    dif = max(np.max(np.abs(r["cdf"] / r2["cdf"] - 1)), np.max(np.abs(r["sf"] / r2["sf"] - 1)))
    print("  time: %.2f s; max relative change with d = 32000: %.1e\n" % (t, dif))
    return t, dif


# ---------------------------------------------------------------------------
# (4) Case B with a common shape parameter
# ---------------------------------------------------------------------------
def common_shape():
    kB, lB = np.array(rv.CASE_B["k"]), np.array(rv.CASE_B["lam"])
    kbar = kB.mean()
    lbar = lB * np.array([gamma(1 + 1 / k) for k in kB]) / gamma(1 + 1 / kbar)   # same means
    print("Case B with the shapes replaced by their mean, kbar = %.4f (scales %s)"
          % (kbar, np.array2string(lbar, precision=4)))
    s = np.linspace(0.01, 14.0, 1400)
    ex = wsum(kB, lB, smax=14.0, d=11200, s=s)
    ap = wsum(np.full(3, kbar), lbar, smax=14.0, d=11200, s=s)
    for p in (1e-3, 1e-5, 1e-7):
        x = np.exp(np.interp(np.log(p), np.log(ex["cdf"]), np.log(s)))
        a = wsum(np.full(3, kbar), lbar, smax=14.0, d=11200, s=[x])["cdf"][0]
        e = wsum(kB, lB, smax=14.0, d=11200, s=[x])["cdf"][0]
        print("  exact F = %.0e at s = %.4f: approximate F = %.3e (%.1f%% smaller)" % (p, x, a, 100 * (1 - a / e)))
    for p in (1e-3, 1e-5):
        x = np.exp(np.interp(-np.log(p), -np.log(ex["sf"]), np.log(s)))
        a = wsum(np.full(3, kbar), lbar, smax=14.0, d=11200, s=[x])["sf"][0]
        e = wsum(kB, lB, smax=14.0, d=11200, s=[x])["sf"][0]
        print("  exact 1-F = %.1e at s = %.4f: approximate 1-F = %.2e" % (e, x, a))
    print()

# ---------------------------------------------------------------------------
# (5) Fig. 1: four-tap V2V channel (Sen and Matolak, 2008, Table V)
# ---------------------------------------------------------------------------
def v2v(nmc=20_000_000, seed=20261208):
    """Outage and exceedance curves. Each point is one run of the chain with
    s_max equal to its threshold (no interpolation): d = 10000 for the outage,
    w close to 2e-4 for the exceedance."""
    beta = np.array([3.19, 1.61, 1.63, 1.73])        # envelope shapes
    energy = np.array([0.88, 0.08, 0.03, 0.01])      # tap energies
    kP = beta / 2                                    # tap powers are Weibull(beta/2)
    lP = energy / np.array([gamma(1 + 2 / b) for b in beta])
    kR, lR = np.ones(4), energy                      # Rayleigh taps: exponential powers
    gbar_dB = np.arange(0, 26)
    s_out = 10.0 ** (-gbar_dB / 10)                  # gamma_th = 0 dB
    thr_dB = np.arange(0, 9.01, 0.5)
    s_exc = 10.0 ** (thr_dB / 10)

    def curves(fac):
        def at(k, lam, s, d, key):
            return np.array([wsum(k, lam, smax=x, d=dd, s=[x])[key][0] for x, dd in zip(s, d)])
        d_out = [10000 * fac] * s_out.size
        d_exc = [fac * max(1, round(x / 2e-4)) for x in s_exc]
        return (at(kP, lP, s_out, d_out, "cdf"), at(kR, lR, s_out, d_out, "cdf"),
                at(kP, lP, s_exc, d_exc, "sf"), at(kR, lR, s_exc, d_exc, "sf"))

    t0 = time.perf_counter()
    out_meas, out_rayl, exc_meas, exc_rayl = curves(1)
    tV = time.perf_counter() - t0
    print("V2V curves (%d points): %.1f s (power shapes %s, sum %.3f)"
          % (2 * (s_out.size + s_exc.size), tV, np.array2string(kP, precision=3), kP.sum()))
    print("outage at 20 dB: measured %.3e, Rayleigh %.3e" % (out_meas[20], out_rayl[20]))
    print("exceedance at 6 dB: measured %.3e, Rayleigh %.3e" % (exc_meas[12], exc_rayl[12]))
    print("exceedance at 8 dB: measured %.3e, Rayleigh %.3e" % (exc_meas[16], exc_rayl[16]))
    chk = curves(2)
    print("doubling d: largest relative change %.1e"
          % max(np.max(np.abs(a / b - 1)) for a, b in zip((out_meas, out_rayl, exc_meas, exc_rayl), chk)))
    # SNR at which the outage probability equals 1e-6 (horizontal gap between the curves)
    g6 = [np.interp(np.log(1e-6), np.log(o[::-1]), gbar_dB[::-1]) for o in (out_meas, out_rayl)]
    print("SNR for outage 1e-6: measured shapes %.2f dB, Rayleigh %.2f dB (gap %.2f dB)"
          % (g6[0], g6[1], g6[1] - g6[0]))

    # Monte Carlo check (event counts), measured shapes and Rayleigh taps
    rng = np.random.default_rng(seed)
    S = sum(lam * rng.weibull(k, nmc) for k, lam in zip(kP, lP))
    S.sort()
    SR = sum(lam * rng.exponential(1.0, nmc) for lam in lR)
    SR.sort()
    n_out, n_outR = np.searchsorted(S, s_out), np.searchsorted(SR, s_out)
    n_exc = nmc - np.searchsorted(S, s_exc, side="right")
    n_excR = nmc - np.searchsorted(SR, s_exc, side="right")
    for lo in (10_000, 1_000):
        dev = []
        for n, p in ((n_out, out_meas), (n_outR, out_rayl), (n_exc, exc_meas), (n_excR, exc_rayl)):
            ok = n >= lo
            dev.append(np.max(np.abs(n[ok] / nmc / p[ok] - 1)))
        print("max |MC/chain - 1| (>= %d events): %.4f" % (lo, max(dev)))
    zmax = 0.0
    for n, p in ((n_out, out_meas), (n_outR, out_rayl), (n_exc, exc_meas), (n_excR, exc_rayl)):
        ok = n >= 100
        zmax = max(zmax, np.max(np.abs(n[ok] - nmc * p[ok]) / np.sqrt(nmc * p[ok] * (1 - p[ok]))))
    print("largest |z| of the Monte Carlo counts (>= 100 events): %.1f" % zmax)
    return dict(gbar_dB=gbar_dB, s_out=s_out, out_meas=out_meas, out_rayl=out_rayl,
                n_out=n_out, n_outR=n_outR, thr_dB=thr_dB, s_exc=s_exc, exc_meas=exc_meas,
                exc_rayl=exc_rayl, n_exc=n_exc, n_excR=n_excR, nmc=nmc, time=tV)


def ber_capacity(d_ber=2000, d_cap=8000):
    """Expectations over S as weighted sums of the state probabilities, Rayleigh taps
    (exponential powers with the V2V energies), against closed forms."""
    from scipy.special import erfc
    import mpmath as mp
    energy = (0.88, 0.08, 0.03, 0.01)

    def pi_k(g):
        return [mp.fprod([gk / (gk - gj) for j, gj in enumerate(g) if j != i]) for i, gk in enumerate(g)]

    def ber_exact(gbar):          # BPSK with MRC over distinct exponential branches
        with mp.workdps(60):
            g = [mp.mpf(repr(e)) * gbar for e in energy]
            return float(mp.fsum(p * (1 - mp.sqrt(gk / (1 + gk))) / 2 for p, gk in zip(pi_k(g), g)))

    def cap_exact(gbar):          # E[log2(1 + gbar S)]
        with mp.workdps(60):
            g = [mp.mpf(repr(e)) * gbar for e in energy]
            return float(mp.fsum(p * mp.exp(1 / gk) * mp.e1(1 / gk) for p, gk in zip(pi_k(g), g)) / mp.log(2))

    def expect(fun, smax, d, tail):
        def one(dd):
            f, last, w = chain_once((1.0,) * 4, energy, smax, dd)
            mid = (np.arange(1, dd + 1) - 0.5) * w
            return float(np.dot(f, fun(mid))) + last * tail
        return (4 * one(2 * d) - one(d)) / 3

    worst = 0.0
    for gdb in (10, 20, 30, 40):
        gbar = 10 ** (gdb / 10)
        smax = 60.0 / gbar                      # Q(sqrt(120)) ~ 1e-27: no visible mass above smax
        v = expect(lambda x: 0.5 * erfc(np.sqrt(gbar * x)), smax, d_ber, 0.5 * erfc(np.sqrt(gbar * smax)))
        worst = max(worst, abs(v / ber_exact(gbar) - 1))
    print("BPSK average BER, Rayleigh taps, 10-40 dB: largest relative error %.1e (d = %d)" % (worst, d_ber))
    worst = 0.0
    for gdb in (0, 10, 20, 30):
        gbar = 10 ** (gdb / 10)
        v = expect(lambda x: np.log2(1 + gbar * x), 40.0, d_cap, 0.0)   # P(S > 40) ~ 2e-20
        worst = max(worst, abs(v / cap_exact(gbar) - 1))
    print("Ergodic capacity, Rayleigh taps, 0-30 dB: largest relative error %.1e (d = %d)" % (worst, d_cap))

    # measured shapes (no closed form): values at 20 dB, with the change when d is doubled
    beta = np.array([3.19, 1.61, 1.63, 1.73])
    kP = tuple(beta / 2)
    lP = tuple(np.array(energy) / np.array([gamma(1 + 2 / b) for b in beta]))
    gbar = 100.0

    def expect_m(fun, smax, d, tail):
        def one(dd):
            f, last, w = chain_once(kP, lP, smax, dd)
            mid = (np.arange(1, dd + 1) - 0.5) * w
            return float(np.dot(f, fun(mid))) + last * tail
        return (4 * one(2 * d) - one(d)) / 3

    smax = 60.0 / gbar
    b = [expect_m(lambda x: 0.5 * erfc(np.sqrt(gbar * x)), smax, d, 0.5 * erfc(np.sqrt(gbar * smax)))
         for d in (4000, 8000)]
    c = [expect_m(lambda x: np.log2(1 + gbar * x), 12.0, d, np.log2(1 + gbar * 12.0)) for d in (20000, 40000)]
    print("Measured shapes, 20 dB: average BER %.3e (change with 2d: %.0e), ergodic capacity %.4f bit/s/Hz "
          "(change with 2d: %.0e)" % (b[1], abs(b[0] / b[1] - 1), c[1], abs(c[0] / c[1] - 1)))


FMT = ["%g", "%.17g", "%.17g", "%.17g", "%d", "%d"]


def write_csv(v, outdir):
    np.savetxt(outdir / "v2v_outage.csv",
               np.column_stack([v["gbar_dB"], v["s_out"], v["out_meas"], v["out_rayl"],
                                v["n_out"], v["n_outR"]]),
               delimiter=",", comments="", fmt=FMT,
               header="gbar_dB,s,outage_measured,outage_rayleigh,mc_measured_events,mc_rayleigh_events")
    np.savetxt(outdir / "v2v_exceedance.csv",
               np.column_stack([v["thr_dB"], v["s_exc"], v["exc_meas"], v["exc_rayl"],
                                v["n_exc"], v["n_excR"]]),
               delimiter=",", comments="", fmt=FMT,
               header="threshold_dB,s,exceed_measured,exceed_rayleigh,mc_measured_events,mc_rayleigh_events")


def make_figure(v):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 400,
    })
    cm, cr = "#1f4e9c", "#9a9a9a"                   # measured shapes, Rayleigh taps
    n = v["nmc"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.5, 4.3))
    for ax, x, yR, yM, cR, cM in [(a1, v["gbar_dB"], v["out_rayl"], v["out_meas"], v["n_outR"], v["n_out"]),
                                  (a2, v["thr_dB"], v["exc_rayl"], v["exc_meas"], v["n_excR"], v["n_exc"])]:
        ax.semilogy(x, yR, color=cr, lw=1.2)
        ax.semilogy(x, yM, color=cm, lw=1.6)
        # Monte Carlo markers where at least 100 events were observed
        ax.semilogy(x[cR >= 100], cR[cR >= 100] / n, "o", ms=3.2, mfc="none", mec=cr, mew=0.8)
        ax.semilogy(x[cM >= 100], cM[cM >= 100] / n, "o", ms=3.2, mfc="none", mec=cm, mew=0.8)
    a1.set(xlabel=r"Average SNR $\bar{\gamma}$ (dB)", ylabel="Outage probability",
           xlim=(-0.8, 25.8), ylim=(1e-8, 2))
    a2.set(xlabel="Threshold relative to mean power (dB)", ylabel="Exceedance probability",
           xlim=(-0.3, 9.3), ylim=(1e-12, 2))
    a1.yaxis.set_major_locator(FixedLocator([1e-8, 1e-6, 1e-4, 1e-2, 1]))
    a2.yaxis.set_major_locator(FixedLocator([1e-12, 1e-9, 1e-6, 1e-3, 1]))
    a1.text(15.5, 6e-2, "Rayleigh taps", color=cr, fontsize=8)
    a1.text(4.0, 2e-5, "Measured shapes", color=cm, fontsize=8)
    a2.text(5.9, 8e-2, "Rayleigh taps", color=cr, fontsize=8)
    a2.text(1.0, 2e-8, "Measured shapes", color=cm, fontsize=8)
    fig.tight_layout(h_pad=1.4)
    for ax, letter in ((a1, "a"), (a2, "b")):
        ax.text(-0.25, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
    return fig


def main(outdir="."):
    outdir = pathlib.Path(outdir)
    times = table1()
    chain_properties()
    t12 = twelve()
    common_shape()
    v = v2v()
    ber_capacity()
    write_csv(v, outdir)
    fig = make_figure(v)
    fig.savefig(outdir / "fig_aplicacao.pdf")
    return dict(times=times, twelve=t12, v2v=v), fig


if __name__ == "__main__":
    main()
