# Weibull sums with arbitrary parameters: Markov chain approach

Code for the letter "A Markov Chain Approach to Weibull Sums With Arbitrary
Parameters: Accurate Evaluation in Both Tails".

The CDF and the CCDF of a sum of independent Weibull variates with arbitrary
shape and scale parameters are obtained from a non-homogeneous Markov chain,
f = b P_1 P_2 ... P_L, with one transition matrix per summand.

## Requirements

Python 3 with NumPy. The scripts that reproduce the results also need SciPy,
mpmath and Matplotlib. The results of the letter were obtained with Python 3.13
and NumPy 2.5.

## Files

| File | Contents |
|---|---|
| `weibull_sum_chain.py` | The method: `chain_once(k, lam, smax, d)` (one pass of the chain) and `wsum(k, lam, smax, d, s)` (CDF and CCDF at the thresholds `s`, with Richardson extrapolation, without interpolation). Requires only NumPy. |
| `run_examples.py` | Results obtained with the chain: Table I; order of convergence, rounding error and coupling bound (Sections III and IV); the twelve-summand example; Case B with a common shape; Fig. 1, one run of the chain per threshold, with the check by doubling `d` and a Monte Carlo check; average BER and ergodic capacity checks (Section V). About 3 to 6 min, about half of it for the Fig. 1 curves and their check. Writes `fig_aplicacao.pdf`, `v2v_outage.csv` and `v2v_exceedance.csv`. |
| `compare_methods.py` | Comparisons of Section IV: checks of the implementations of the other methods; Table II; precision floors; Gil-Pelaez inversion with exact references; Table III and the settings of Figs. 3-5 of Almeida Garcia et al. (2021); cost of the series of Almeida Garcia et al. (2026) in the example of Section V. About 10 min. |
| `competitors.py` | Implementations of the other methods: series of Almeida Garcia et al. (2021) and (2026), double power series of Leipnik and Pearce (2004), Laguerre series of Yilmaz and Alouini (2009), Gil-Pelaez inversion, trapezoidal convolution. The source equation of each is given in the code. |
| `reference_values.py` | High-precision references (convolution integrals with mpmath, exact hypoexponential distribution). `python reference_values.py` recomputes the stored values (about 2 min). |

## Usage

```python
from weibull_sum_chain import wsum
r = wsum(k=(2.37, 4.81), lam=(1, 1.5), smax=8, d=3200, s=[0.5, 2.5, 4.5, 6.5, 7.5])
r["cdf"], r["sf"]          # F_S(s) and 1 - F_S(s), each computed directly
```

Thresholds that are multiples of `w = smax / d` are read from one run of the
chain, as sums of the state probabilities. Any other threshold `s >= w` gets a
run of its own, with `smax = s` and `ceil(s / w)` intervals, so that `s` is the
upper end of the last interval: no interpolation is used. In the example above,
`s = 0.5, 2.5, ...` are multiples of `w = 1/400` and one run serves all of them.
The probability above `smax` is kept in the last state, so `smax` involves no
truncation. To choose `d`, let the
smallest threshold and the smallest scale span about 200 intervals, and check
the result by doubling `d`.

The convolutions use `numpy.convolve`, which evaluates the sums directly. Do not
replace it by an FFT-based convolution (`scipy.signal.fftconvolve`, or
`scipy.signal.convolve` with its automatic method): the FFT has an absolute
rounding error that destroys the relative accuracy in the tails.

```
python run_examples.py
python compare_methods.py
```

The folder `outputs/` holds the printed output of both scripts and the files
written by `run_examples.py`, as obtained for the letter.
