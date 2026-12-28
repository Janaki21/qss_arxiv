import numpy as np
from qss import calibrated, exponents, stationary_surrogate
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
