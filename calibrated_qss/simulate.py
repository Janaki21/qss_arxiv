"""Step 1: signals with a known answer. Does each index recover it?"""
from pathlib import Path
import numpy as np
import pandas as pd
from qss import calibrated

FS, SECONDS = 100, 300


def noise(beta, n, rng):
    f = np.fft.rfftfreq(n, 1 / FS)
    a = np.zeros_like(f); a[f >= .5] = f[f >= .5] ** (-beta / 2)
    x = np.fft.irfft(a * (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))), n)
    return x / x.std()


def signal(beta, drift, rng, block_s=10):
    """Aperiodic noise whose exponent varies between blocks with sd = drift (0 = steady)."""
    n = SECONDS * FS
    if drift == 0:
        return noise(beta, n, rng)
    return np.concatenate([noise(b, block_s * FS, rng)
                           for b in rng.normal(beta, drift, SECONDS // block_s)])


def main(n_rep=30, out="results"):
    Path(out).mkdir(exist_ok=True); rows = []
    for beta in (1.0, 1.5, 2.0, 2.5, 3.0):
        for drift in (0, .1, .2, .3):
            for r in range(n_rep):
                rng = np.random.default_rng([int(beta * 10), int(drift * 10), r])
                rows.append(dict(true_beta=beta, true_drift=drift, rep=r)
                            | calibrated(signal(beta, drift, rng), FS, rng, 50))
    d = pd.DataFrame(rows); d.to_csv(f"{out}/simulation.csv", index=False)
    print(d.groupby(["true_drift", "true_beta"])[["exponent", "raw_qss", "excess"]].mean().round(3).to_string())
    s = d[d.true_drift == 0]
    print("\nSteady signals only: correlation of index with true exponent")
    print(s[["raw_qss", "excess"]].corrwith(s.true_beta).round(3).to_string())
    print("false 'unsteady' rate at p<.05:", round((s.p_unsteady < .05).mean(), 3))
    print("detection rate by drift:\n", d.groupby("true_drift").p_unsteady.apply(lambda p: (p < .05).mean()).round(2).to_string())


if __name__ == "__main__":
    main()
