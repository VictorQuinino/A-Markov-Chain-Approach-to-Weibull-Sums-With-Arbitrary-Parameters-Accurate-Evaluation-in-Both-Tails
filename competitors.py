"""
Implementations of the methods compared with the Markov chain in the letter.

  series_2021_cdf      Almeida Garcia et al. (2021), i.i.d. Weibull: recursion (5a)-(5b)
                       and CDF (16), in double or extended precision
  series_2026_cdf      Almeida Garcia et al. (2026), unified framework with a common
                       theta (Section V), applied to Weibull summands
  leipnik_cdf          Leipnik and Pearce (2004), eq. (5.1): double power series of the
                       density of two Weibull summands, integrated term by term
  laguerre_cdf         Yilmaz and Alouini (2009), Corollary III (Laguerre series)
  gil_pelaez_cdf       Gil-Pelaez inversion with a numerically computed characteristic
                       function
  trapezoidal_cdf      trapezoidal convolution of the CDFs (as in Amari and Misra, 2009)

The Weibull mapping of the 2026 framework is not given in that paper; it follows
from expanding exp(-(x/lam)^k) in the density and transforming term by term:
    Psi = k / lam^k,  beta = k,  and, with k = m theta (m integer),
    eta_{m n} = (-1)^n Gamma(k (n + 1)) / (n! lam^{k n}),  zero at other indices.
For i.i.d. summands it reproduces eq. (16) of the 2021 letter (checked in
compare_methods.py).

Requires NumPy, SciPy and mpmath.
"""
import math
import time
from fractions import Fraction
from functools import reduce

import mpmath as mp
import numpy as np
from scipy.special import gammaln


def _m(x):
    return mp.mpf(repr(float(x)))


# ---------------------------------------------------------------------------
# Almeida Garcia et al. (2021): i.i.d. Weibull(k, lam), N summands
# ---------------------------------------------------------------------------
def series_2021_cdf(k, lam, N, z, dps=None, tmax=4000, return_info=False):
    """F_S(z) from eqs. (5a), (5b) and (16) of the 2021 letter.

    dps=None: double precision (Python floats); otherwise mpmath with dps digits.
    Stops after three consecutive terms below the working precision relative to
    the partial sum. With return_info, also returns the number of terms.
    """
    if dps is None:
        G = math.gamma
        k, lam, z = float(k), float(lam), float(z)
        d = [G(k) ** N]
        c = (1 / lam) ** k
        pref = z ** (k * N) * k ** N * (1 / lam) ** (N * k)
        tot = d[0] / G(N * k + 1)
        small, tol = 0, 1e-17
        for i in range(1, tmax):
            s = 0.0
            for l in range(1, i + 1):
                s += (d[i - l] * (-i + l * N + l) * (-1) ** l
                      * math.exp(math.lgamma(l * k + k) - math.lgamma(l + 1) + l * math.log(c)))
            d.append(s / (i * G(k)))
            term = d[i] * math.exp(i * k * math.log(z) - math.lgamma(i * k + N * k + 1))
            tot += term
            small = small + 1 if abs(term) <= tol * abs(tot) else 0
            if small >= 3:
                break
        return (pref * tot, i + 1) if return_info else pref * tot
    with mp.workdps(dps):
        k, lam, z = _m(k), _m(lam), _m(z)
        c = -(1 / lam) ** k
        Gk = mp.gamma(k)
        a = [mp.gamma(l * k + k) * c ** l / mp.factorial(l) for l in range(tmax + 1)]
        d = [Gk ** N]
        pref = z ** (k * N) * k ** N * (1 / lam) ** (N * k)
        tot = d[0] / mp.gamma(N * k + 1)
        small, tol = 0, mp.mpf(10) ** (-dps + 5)
        for i in range(1, tmax):
            d.append(mp.fsum(d[i - l] * (-i + l * N + l) * a[l] for l in range(1, i + 1)) / (i * Gk))
            term = d[i] * z ** (i * k) / mp.gamma(i * k + N * k + 1)
            tot += term
            small = small + 1 if abs(term) <= tol * abs(tot) else 0
            if small >= 3:
                break
        return (pref * tot, i + 1) if return_info else pref * tot


def series_2021_double(k, lam, N, z):
    """Double-precision series; nan where the terms overflow."""
    try:
        return series_2021_cdf(k, lam, N, z)
    except OverflowError:
        return float("nan")


def series_2021_converged(k, lam, N, z, which="F", rel=1e-10, dps0=30):
    """Increase the working precision (by factors of 1.5) until F, or 1 - F when
    which = "S", agrees to rel at two successive precisions.
    Returns (value, digits, terms)."""
    prev, dps = None, dps0
    while dps <= 2000:
        v, n = series_2021_cdf(k, lam, N, z, dps=dps, return_info=True)
        with mp.workdps(dps):
            val = v if which == "F" else 1 - v
        if prev is not None and abs(val / prev - 1) < rel:
            return val, dps, n
        prev, dps = val, int(dps * 1.5)
    raise RuntimeError("no convergence up to 2000 digits")


# ---------------------------------------------------------------------------
# Almeida Garcia et al. (2026): common theta, Weibull mapping (see module docstring)
# ---------------------------------------------------------------------------
def common_theta(ks):
    """Largest theta such that every k is an integer multiple of it (decimal input)."""
    fr = [Fraction(str(float(k))).limit_denominator(10**6) for k in ks]
    den = reduce(lambda a, b: a * b // math.gcd(a, b), [f.denominator for f in fr])
    nums = [int(f * den) for f in fr]
    g = reduce(math.gcd, nums)
    return Fraction(g, den), [n // g for n in nums]


def series_2026_cdf(ks, lams, x, dps, checkpoints=None, stop_tol=None, max_terms=10**6,
                    time_limit=None):
    """F_S(x) by the series of the 2026 framework, mpmath with dps digits.

    checkpoints: list of term counts at which to record the partial sum.
    stop_tol:    if given, stop after three consecutive nonzero terms below
                 stop_tol relative to the partial sum (a naive stopping rule).
    Returns a list of (terms, partial sum, largest |term| so far, seconds).
    """
    t0 = time.perf_counter()
    rows = []
    with mp.workdps(dps):
        theta, ms = common_theta(ks)
        th = mp.mpf(theta.numerator) / theta.denominator
        ks_m = [_m(k) for k in ks]
        lam_m = [_m(v) for v in lams]
        x = _m(x)
        Psi = mp.fprod([k / l ** k for k, l in zip(ks_m, lam_m)])
        B = mp.fsum(ks_m)
        L = len(ks)
        etas = [dict() for _ in range(L)]
        prods = [[] for _ in range(L)]          # Cauchy products of the first l+1 sequences
        tot, maxt, lx = mp.mpf(0), mp.mpf(0), mp.log(x)
        cps = set(checkpoints or [])
        last = max(cps) if cps else max_terms
        small = 0
        for i in range(last + 1):
            for l in range(L):
                if i % ms[l] == 0:
                    n, kk = i // ms[l], ks_m[l]
                    etas[l][i] = (-1) ** n * mp.exp(mp.loggamma(kk * (n + 1)) - mp.loggamma(n + 1)
                                                    - kk * n * mp.log(lam_m[l]))
            prods[0].append(etas[0].get(i, mp.mpf(0)))
            for l in range(1, L):
                prods[l].append(mp.fsum(prods[l - 1][i - j] * v for j, v in etas[l].items() if j <= i))
            dd = prods[L - 1][i]
            if dd != 0:
                e = i * th + B
                term = dd * mp.exp(e * lx - mp.loggamma(1 + e))
                tot += term
                maxt = max(maxt, abs(term))
                if stop_tol is not None:
                    small = small + 1 if abs(term) <= stop_tol * abs(tot) else 0
                    if small >= 3 and i > 10:
                        rows.append((i + 1, Psi * tot, Psi * maxt, time.perf_counter() - t0))
                        return rows
            if i in cps:
                rows.append((i, Psi * tot, Psi * maxt, time.perf_counter() - t0))
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                rows.append((i, None, Psi * maxt, time.perf_counter() - t0))
                break
    return rows


# ---------------------------------------------------------------------------
# Leipnik and Pearce (2004), eq. (5.1): two Weibull summands
# ---------------------------------------------------------------------------
def leipnik_cdf(k, lam, s, N, dps=200):
    """F_S(s) from the double power series of the density, integrated term by term:
       F_S(s) = sum_{n1, n2 < N} c1(n1) c2(n2) Gamma(a1) Gamma(a2) / Gamma(a1 + a2 + 1) s^(a1 + a2),
       c(n) = (k / lam^k) (-1)^n / (n! lam^(k n)),  a = k (n + 1).
    Returns (value, largest |term|)."""
    with mp.workdps(dps):
        s = _m(s)
        ls = mp.log(s)
        seq = []
        for kk, ll in zip(k, lam):
            kk, ll = _m(kk), _m(ll)
            a = [kk * (n + 1) for n in range(N)]
            # log |c(n) Gamma(a)| and sign
            lc = [mp.log(kk) - kk * mp.log(ll) - mp.loggamma(n + 1) - kk * n * mp.log(ll) + mp.loggamma(a[n])
                  for n in range(N)]
            seq.append((a, lc))
        (a1, c1), (a2, c2) = seq
        tot, maxt = mp.mpf(0), mp.mpf(0)
        for n1 in range(N):
            for n2 in range(N):
                e = a1[n1] + a2[n2]
                t = mp.exp(c1[n1] + c2[n2] - mp.loggamma(e + 1) + e * ls)
                if (n1 + n2) % 2:
                    t = -t
                tot += t
                if abs(t) > maxt:
                    maxt = abs(t)
        return tot, maxt


# ---------------------------------------------------------------------------
# Yilmaz and Alouini (2009), Corollary III: power-Weibull W(xi, Omega), Omega = mean
# ---------------------------------------------------------------------------
def _hyp1f1_neg(a, b, x):
    """1F1(a; b; -x) for integers a > b, via Kummer: exp(-x) 1F1(b - a; b; x), a polynomial."""
    m = a - b
    term, s = mp.mpf(1), mp.mpf(1)
    for j in range(m):
        term *= mp.mpf(-m + j) / ((b + j) * (j + 1)) * x
        s += term
    return mp.exp(-x) * s


def laguerre_cdf(xis, Omegas, r, N, dps=80):
    """F(r) of the sum of independent Weibull variates with shapes xi and means Omega,
    from Corollary III of Yilmaz and Alouini (2009) with N + 1 terms:
      F(r) = (r/Omega_T)^L / L! sum_{n=0}^{N} 1F1(n+L; L+1; -r/Omega_T) sum_{k1+..+kL=n} prod_l E_{k_l},
      E_k = sum_{j<=k} (-1)^j / j! C(k, k-j) (1/Omega_T)^j E[X^j],  Omega_T = 2 sum(Omega) / L."""
    with mp.workdps(dps):
        L = len(xis)
        xis = [_m(v) for v in xis]
        Om = [_m(v) for v in Omegas]
        r = _m(r)
        OT = 2 * mp.fsum(Om) / L
        phi = 1 / OT
        seqs = []
        for xi, o in zip(xis, Om):
            lam = o / mp.gamma(1 + 1 / xi)
            mom = [lam ** j * mp.gamma(1 + j / xi) for j in range(N + 1)]
            seqs.append([mp.fsum((-1) ** j / mp.factorial(j) * mp.binomial(k, k - j) * phi ** j * mom[j]
                                 for j in range(k + 1)) for k in range(N + 1)])
        prod = seqs[0]
        for sq in seqs[1:]:
            prod = [mp.fsum(prod[i] * sq[n - i] for i in range(n + 1)) for n in range(N + 1)]
        x = r / OT
        if L == 1:
            terms = [(-mp.expm1(-x) / x) * prod[0]] + [_hyp1f1_neg(n + 1, 2, x) * prod[n] for n in range(1, N + 1)]
        else:
            terms = [mp.hyp1f1(L, L + 1, -x) * prod[0]] + [_hyp1f1_neg(n + L, L + 1, x) * prod[n]
                                                           for n in range(1, N + 1)]
        return x ** L / mp.factorial(L) * mp.fsum(terms)


# ---------------------------------------------------------------------------
# Gil-Pelaez inversion
# ---------------------------------------------------------------------------
_GX, _GW = np.polynomial.legendre.leggauss(8)


def _panels(edges):
    """Nodes and weights of the composite 8-point Gauss-Legendre rule."""
    a, b = edges[:-1], edges[1:]
    x = (0.5 * (b - a))[:, None] * _GX[None, :] + (0.5 * (a + b))[:, None]
    w = (0.5 * (b - a))[:, None] * _GW[None, :]
    return x.ravel(), w.ravel()


def _cf_quad(t, k, lam, X, npan, power=1):
    """phi(t) = 1 + i t int_0^X exp(i t x) S(x) dx, with x = X v^power, v in (0, 1)."""
    v, wv = _panels(np.linspace(0.0, 1.0, npan + 1))
    x = X * v ** power
    wx = wv * X * power * v ** (power - 1)
    Sx = np.exp(-(x / lam) ** k) * wx
    out = np.empty(t.shape, complex)
    for i in range(0, t.size, 500):
        tt = t[i:i + 500]
        out[i:i + 500] = 1 + 1j * tt * (np.exp(1j * np.outer(tt, x)) @ Sx)
    return out


def _cf_series(t, k, lam):
    """Convergent expansion of the characteristic function for k < 1, lam t >= 2."""
    tau = lam * t
    out = np.zeros(t.shape, complex)
    for lo, hi, M in [(2, 10, 90), (10, 100, 30), (100, np.inf, 14)]:
        sel = (tau >= lo) & (tau < hi)
        if not sel.any():
            continue
        m = np.arange(M)
        a = k * (m + 1)
        logc = gammaln(a) - gammaln(m + 1) + np.log(k)
        ph = (-1.0) ** m * np.exp(1j * np.pi * a / 2)
        out[sel] = np.exp(logc[None, :] - a[None, :] * np.log(tau[sel])[:, None]) @ ph
    return out


def cf_weibull(t, k, lam, Tmax):
    """Characteristic function of a Weibull variate, computed numerically from its CCDF
    (the CCDF is negligible beyond X = lam 42^(1/k), where it is below 6e-19)."""
    X = lam * 42.0 ** (1 / k)
    if k >= 1:
        return _cf_quad(t, k, lam, X, int(max(400, X * Tmax / 1.5)), power=1)
    out = np.empty(t.shape, complex)
    small = lam * t < 2
    if small.any():
        out[small] = _cf_quad(t[small], k, lam, X, 3000, power=4)
    if (~small).any():
        out[~small] = _cf_series(t[~small], k, lam)
    return out


def gil_pelaez_cdf(cf, s, T):
    """F_S(s) = 1/2 - (1/pi) int_0^T Im[exp(-i t s) phi(t)] / t dt, composite Gauss-Legendre."""
    hmax = np.pi / (4 * s)
    e, t = [0.0], 0.0
    while t < T:
        t += min(hmax, max(0.002, t / 20))
        e.append(t)
    tt, ww = _panels(np.array(e))
    acc = 0.0
    for i in range(0, tt.size, 200000):
        t_, w_ = tt[i:i + 200000], ww[i:i + 200000]
        acc += np.sum(w_ * np.imag(np.exp(-1j * t_ * s) * cf(t_)) / t_)
    return 0.5 - acc / np.pi


def weibull_sum_cf(k, lam, T):
    """Characteristic function of the Weibull sum, for use with gil_pelaez_cdf."""
    return lambda t: np.prod([cf_weibull(t, kk, ll, T) for kk, ll in zip(k, lam)], axis=0)


# ---------------------------------------------------------------------------
# Trapezoidal convolution of the CDFs (two summands)
# ---------------------------------------------------------------------------
def trapezoidal_cdf(k, lam, s, m):
    """F_S(s) = int_0^s F_1(s - x) dF_2(x), trapezoidal rule with m panels."""
    x = np.linspace(0.0, s, m + 1)
    F1 = -np.expm1(-((s - x) / lam[0]) ** k[0])
    F2 = -np.expm1(-(x / lam[1]) ** k[1])
    return np.sum(0.5 * (F1[1:] + F1[:-1]) * np.diff(F2))
