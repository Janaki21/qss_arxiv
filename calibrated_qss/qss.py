"""Null-calibrated quasi-steady-state (QSS) stability of the aperiodic exponent.

Raw index:   QSS = 1 - sd(b) / mean(b), with b the exponent in successive windows.
Problem:     even a perfectly stationary signal gives sd(b) > 0, because each window
             is a finite sample; and dividing by mean(b) ties the index to the slope.
Calibration: excess = log2(sd(b) / sd expected from a stationary signal with the
             same power spectrum). 0 = as steady as estimation allows, >0 = less steady.
"""
import numpy as np
from scipy.signal import welch

WIN_S = 10                       # non-overlapping, so neighbours share no samples
FIT, PEAKS = (2, 30), (7, 16)    # leave out alpha and spindle peaks


def exponents(x, fs, win_s=WIN_S, method="line"):
    n = int(win_s * fs)
    w = x[:len(x) // n * n].reshape(-1, n)
    f, p = welch(w, fs, nperseg=int(2 * fs), axis=-1)
    if method == "specparam":
        return _specparam(f, p)
    m = (f >= FIT[0]) & (f <= FIT[1]) & ~((f >= PEAKS[0]) & (f <= PEAKS[1]))
    return -np.polyfit(np.log10(f[m]), np.log10(p[:, m]).T, 1)[0]


def _specparam(f, p):
    """Robustness only: aperiodic exponent from specparam (fixed mode, peaks modelled)."""
    from specparam import SpectralModel
    out = []
    for row in p:
        model = SpectralModel(aperiodic_mode="fixed", max_n_peaks=4, peak_width_limits=(1, 8),
                              min_peak_height=.1, verbose=False)
        model.fit(f, row, list(FIT))
        out.append(model.get_params("aperiodic")[-1])
    return np.array(out)


def raw_qss(b):
    return 1 - b.std(ddof=1) / abs(b.mean())


def lag1(b, keep=None):
    """Lag-1 autocorrelation; with rejected windows, only truly adjacent pairs count."""
    d = b - b.mean()
    if keep is None or keep.all():
        return float((d[1:] * d[:-1]).sum() / (d ** 2).sum())
    pos = np.flatnonzero(keep)
    adj = np.diff(pos) == 1
    if adj.sum() < 5:
        return np.nan
    return float((d[1:] * d[:-1])[adj].mean() / (d ** 2).mean())


def stationary_surrogate(x, rng):
    """Same spectrum over the whole segment, with all changes over time removed."""
    s = np.fft.rfft(x - x.mean())
    phase = np.exp(2j * np.pi * rng.random(len(s)))
    phase[0] = 1
    if len(x) % 2 == 0:
        phase[-1] = 1
    return np.fft.irfft(np.abs(s) * phase, n=len(x))


def fill_rejected(x, keep, n):
    """Replace rejected windows by mirrored neighbouring good signal, cross-faded.

    The filled samples only stop an artifact entering the surrogate's spectrum. They are
    never analysed: real and surrogate values both use the kept windows alone.
    """
    x = x[:len(keep) * n].copy()
    edges = np.flatnonzero(np.diff(np.r_[1, keep.astype(int), 1]))
    runs = edges.reshape(-1, 2)                       # rejected runs, in windows
    good = x.copy()
    for k, (a, b) in enumerate(runs):
        left0 = runs[k - 1][1] if k else 0
        right1 = runs[k + 1][0] if k + 1 < len(runs) else len(keep)
        size = (b - a) * n
        left = good[left0 * n:a * n]; right = good[b * n:right1 * n]
        w = (np.arange(size) + .5) / size
        l = np.pad(left, (0, size), "symmetric")[len(left):] if len(left) else None
        r = np.pad(right, (size, 0), "symmetric")[:size] if len(right) else None
        x[a * n:b * n] = r if l is None else l if r is None else np.sqrt(1 - w) * l + np.sqrt(w) * r
    return x


def calibrated(x, fs, rng, n_surr=100, keep=None, win_s=WIN_S, method="line"):
    """Raw and calibrated stability. keep = boolean mask of windows that pass artifact checks."""
    if keep is None:
        keep = np.ones(len(x) // int(win_s * fs), bool)
    b = exponents(x, fs, win_s, method)[keep]
    src = x if keep.all() else fill_rejected(x, keep, int(win_s * fs))
    nulls = [exponents(stationary_surrogate(src, rng), fs, win_s, method)[keep] for _ in range(n_surr)]
    sd0 = np.array([n.std(ddof=1) for n in nulls])
    sd = b.std(ddof=1)
    return dict(windows=len(b), exponent=b.mean(), sd=sd, null_sd=sd0.mean(),
                null_exponent=np.mean([n.mean() for n in nulls]),
                raw_qss=raw_qss(b), null_qss=np.mean([raw_qss(n) for n in nulls]),
                excess=np.log2(sd / sd0.mean()), p_unsteady=(1 + (sd0 >= sd).sum()) / (1 + n_surr),
                lag1=lag1(b, keep), lag1_excess=lag1(b, keep) - np.mean([lag1(n, keep) for n in nulls]))


def peaks(x, fs, keep, rng, n_sim=100, win_s=WIN_S):
    """PROPOSED structured noise: tallest spectral peak above the line, beyond peak-free signals."""
    n = int(win_s * fs)

    def tallest(w):
        f, p = welch(w, fs, nperseg=int(2 * fs), axis=-1)
        lp = np.log10(p.mean(axis=0)[1:]); f = f[1:]
        m = (f >= FIT[0]) & (f <= FIT[1]) & ~((f >= PEAKS[0]) & (f <= PEAKS[1]))
        slope, icpt = np.polyfit(np.log10(f[m]), lp[m], 1)
        r = lp - (slope * np.log10(f) + icpt); r[(f < 3) | (f > 30)] = -np.inf
        return r.max(), f[r.argmax()], -slope
    w = x[:len(keep) * n].reshape(-1, n)[keep]
    height, freq, beta = tallest(w)
    N = w.size; g = np.fft.rfftfreq(N, 1 / fs); a = np.zeros_like(g); a[g >= .5] = g[g >= .5] ** (-beta / 2)
    null = np.array([tallest(np.fft.irfft(a * (rng.standard_normal(len(g)) + 1j * rng.standard_normal(len(g))), N)
                             .reshape(-1, n))[0] for _ in range(n_sim)])
    return dict(peak_height=height, peak_freq=freq, peak_excess=height - null.mean(),
                p_peak=(1 + (null >= height).sum()) / (1 + n_sim))
