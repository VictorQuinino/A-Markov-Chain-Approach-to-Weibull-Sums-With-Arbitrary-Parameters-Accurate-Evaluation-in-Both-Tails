"""
Sums of independent Weibull variates with arbitrary shape and scale parameters:
CDF and survival function from a non-homogeneous Markov chain,
f = b P_1 P_2 ... P_L (one transition matrix per summand).

Requires only NumPy. The products f P_l are discrete convolutions evaluated
directly (numpy.convolve sums the products one by one, without the FFT), so
that only sums and products of nonnegative numbers are involved and rounding
errors stay small relative to the probabilities, however small these are.
Do not replace numpy.convolve by scipy.signal.convolve or fftconvolve: these
may use the FFT, whose rounding error is absolute and destroys the relative
accuracy in the tails.
"""
import numpy as np

__all__ = ["weibull_sf", "interval_prob", "chain_once", "wsum"]


def weibull_sf(x, k, lam):
    """Weibull survival function exp(-(x/lam)^k), with value 1 for x < 0."""
    return np.exp(-(np.maximum(x, 0.0) / lam) ** k)


def interval_prob(a, w, k, lam):
    """P(a < X <= a + w) for a Weibull variate, with a >= 0 and w > 0.

    With H(x) = (x/lam)^k, the probability is S(a) * (1 - exp(-D)), where
    S(a) = exp(-H(a)) and D = H(a + w) - H(a). For a > 0,
    D = H(a) * expm1(k * log1p(w / a)); for a = 0, D = H(w). The width w is
    passed directly, so no difference of nearly equal numbers is formed,
    either near the origin or far from it, and expm1 and log1p keep the
    relative accuracy of each factor.
    """
    a = np.asarray(a, dtype=float)
    ha = (a / lam) ** k
    pos = a > 0
    ratio = np.where(pos, w / np.where(pos, a, 1.0), 0.0)
    D = np.where(pos, ha * np.expm1(k * np.log1p(ratio)), (w / lam) ** k)
    return np.exp(-ha) * (-np.expm1(-D))


def _direct_conv(f, g):
    """r[j] = sum_{i <= j} f[i] * g[j - i], j = 0..d-1 (direct sums, no FFT)."""
    return np.convolve(f, g)[: f.size]


def chain_once(k, lam, smax, d):
    """One pass of the chain with d intervals of width w = smax / d.

    States: E_0 = {0}; E_j = ((j-1)w, jw], j = 1..d; E_{d+1} = (smax, inf).
    Returns (f, last, w): f[j-1] approximates P(S in E_j), last = P(S > smax).
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    if k.shape != lam.shape or np.any(k <= 0) or np.any(lam <= 0):
        raise ValueError("k and lam must have the same length and be positive")
    d = int(d)
    w = smax / d
    # first step, from E_0 (Y_0 = 0 is known exactly)
    edges = np.arange(d + 1) * w
    f = interval_prob(edges[:-1], w, k[0], lam[0])
    last = float(weibull_sf(smax, k[0], lam[0]))
    # mid[m] = (m + 1/2) w is the midpoint of state E_{m+1}; it is also the left
    # end of the interval used for g[m + 1] below
    mid = (np.arange(d + 1) + 0.5) * w
    for kl, ll in zip(k[1:], lam[1:]):
        # transition kernel: g[m] = P(E_i -> E_{i+m}), m = 0..d-1
        g = np.empty(d)
        g[0] = interval_prob(0.0, mid[0], kl, ll)
        g[1:] = interval_prob(mid[: d - 1], w, kl, ll)
        # transitions to the last state: P(X > smax - midpoint of E_i), i = 1..d
        last += float(np.dot(f, weibull_sf(mid[d - 1::-1], kl, ll)))
        f = _direct_conv(f, g)
    return f, last, w


def _grid_values(f, last):
    """F at j w and 1 - F at j w, j = 1..d, both as sums of nonnegative terms."""
    cdf = np.cumsum(f)
    sf = np.concatenate((np.cumsum(f[::-1])[::-1][1:], [0.0])) + last
    return cdf, sf


def _richardson(k, lam, smax, d):
    """Grid values F(jw) and 1 - F(jw), j = 1..d, extrapolated from w and w/2."""
    fa, la, _ = chain_once(k, lam, smax, d)
    fb, lb, _ = chain_once(k, lam, smax, 2 * d)
    ca, sa = _grid_values(fa, la)
    cb, sb = _grid_values(fb, lb)
    return (4 * cb[1::2] - ca) / 3, (4 * sb[1::2] - sa) / 3


def wsum(k, lam, smax, d, s):
    """CDF and survival function of the sum at the thresholds s, with
    Richardson extrapolation from the grids w and w/2, w = smax / d.

    Thresholds that are multiples of w (s = r w, 1 <= r <= d) are read from one
    run of the chain: F(s) = f_1 + ... + f_r and 1 - F(s) = f_{r+1} + ... + f_{d+1}.
    Any other threshold s >= w gets a run of its own, with s_max = s and
    ceil(s / w) intervals, so that s is the upper end of the last interval and
    no interpolation is needed.
    Returns a dict with arrays 's', 'cdf' and 'sf'.
    """
    s = np.atleast_1d(np.asarray(s, dtype=float))
    d = int(d)
    w = smax / d
    if np.any(s < w * (1 - 1e-12)):
        raise ValueError("thresholds must be at least w = smax / d")
    r = np.rint(s / w)
    on_grid = (np.abs(s / w - r) <= 1e-9 * np.maximum(r, 1.0)) & (r <= d)
    cdf = np.empty(s.size)
    sf = np.empty(s.size)
    if np.any(on_grid):
        c, v = _richardson(k, lam, smax, d)
        idx = r[on_grid].astype(int) - 1
        cdf[on_grid], sf[on_grid] = c[idx], v[idx]
    for i in np.flatnonzero(~on_grid):
        c, v = _richardson(k, lam, s[i], int(np.ceil(s[i] / w * (1 - 1e-12))))
        cdf[i], sf[i] = c[-1], v[-1]
    return {"s": s, "cdf": cdf, "sf": sf}
