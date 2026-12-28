import numpy as np
from qss import calibrated, exponents, peaks, stationary_surrogate
from simulate import FS, noise, signal


def test_exponent_is_recovered():
    for b in (1., 2., 3.):
        e = np.mean([exponents(noise(b, 30000, np.random.default_rng(s)), FS).mean() for s in range(4)])
        assert abs(e - b) < .12


def test_surrogate_keeps_spectrum():
    x = noise(2, 30000, np.random.default_rng(0)); s = stationary_surrogate(x, np.random.default_rng(1))
    assert np.allclose(np.abs(np.fft.rfft(x))[1:], np.abs(np.fft.rfft(s))[1:])


def mean_excess(drift, beta=2.):
    out = []
    for s in range(60):          # sd of one estimate is about 0.19, so SE is about 0.025
        rng = np.random.default_rng(s); out.append(calibrated(signal(beta, drift, rng), FS, rng, 30)["excess"])
    return np.mean(out)


def test_steady_signal_scores_zero_and_drift_is_detected():
    assert abs(mean_excess(0)) < .1
    assert mean_excess(.3) > .4


def test_rejection_mask_changes_nothing_when_all_windows_are_kept():
    x = noise(2, 30000, np.random.default_rng(3)); keep = np.ones(30, bool)
    a = calibrated(x, FS, np.random.default_rng(4), 10); b = calibrated(x, FS, np.random.default_rng(4), 10, keep)
    assert a == b


def test_added_peak_is_found_and_peak_free_signal_is_not():
    keep = np.ones(30, bool); rng = np.random.default_rng(5); t = np.arange(30000) / FS
    x = noise(1.5, 30000, rng)
    assert abs(np.mean([peaks(noise(1.5, 30000, rng), FS, keep, rng, 30)["peak_excess"] for _ in range(20)])) < .03
    r = peaks(x + .3 * np.sin(2 * np.pi * 10 * t), FS, keep, rng, 30)
    assert r["peak_excess"] > .3 and r["peak_freq"] == 10
