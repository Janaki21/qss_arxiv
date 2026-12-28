"""Check every claim in THEORY.md against signals with a known answer."""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from qss import calibrated, exponents
from simulate import FS, SECONDS, noise

N = SECONDS * FS
T = np.arange(N) / FS


def blocks(bs, rng):
    return np.concatenate([noise(b, 10 * FS, rng) for b in bs])


def bursts(x, f0, rng):
    """Add a rhythm at f0 that is on in a random half of the 10-s windows."""
    on = np.repeat(rng.permutation(30) < 15, 10 * FS)
    return x + .5 * np.sin(2 * np.pi * f0 * T + rng.uniform(0, 6.28)) * on


def steady(beta, r):
    rng = np.random.default_rng([11, int(beta * 10), r]); x = noise(beta, N, rng)
    return [dict(beta=beta, win_s=w, sd=(b := exponents(x, FS, w)).std(ddof=1), mean=b.mean(),
                 raw_qss=1 - b.std(ddof=1) / b.mean()) for w in (5, 10, 20)]


def split(beta, drift, r):
    rng = np.random.default_rng([12, int(beta * 10), int(drift * 100), r])
    true = rng.normal(beta, drift, 30); x = blocks(true, rng)
    b = exponents(x, FS); e = b - true
    return dict(beta=beta, drift=drift, var_b=b.var(ddof=1), var_true=true.var(ddof=1), var_error=e.var(ddof=1),
                cov2=2 * np.cov(true, e)[0, 1], excess=calibrated(x, FS, rng, 50)["excess"])


def assumption(kind, r):
    rng = np.random.default_rng([13, r]); x = noise(2, N, rng)
    if kind == "loudness changes, same slope":
        x = x * np.repeat(np.exp(rng.normal(0, .4, 30)), 10 * FS)
    if kind == "10 Hz rhythm comes and goes (left out of fit)":
        x = bursts(x, 10, rng)
    if kind == "5 Hz rhythm comes and goes (inside fit)":
        x = bursts(x, 5, rng)
    if kind == "steady 5 Hz rhythm (inside fit)":
        x = x + .5 * np.sin(2 * np.pi * 5 * T)
    if kind == "heavy-tailed but steady":
        g = rng.standard_t(4, N); s = np.fft.rfft(g); f = np.fft.rfftfreq(N, 1 / FS)
        a = np.zeros_like(f); a[f >= .5] = 1 / f[f >= .5]; x = np.fft.irfft(s * a, N)
    c = calibrated(x, FS, rng, 99)
    return dict(kind=kind, excess=c["excess"], unsteady=c["p_unsteady"] <= .05)


def main():
    Path("results").mkdir(exist_ok=True); run = Parallel(n_jobs=-1)
    a = pd.DataFrame([row for rows in run(delayed(steady)(b, r) for b in (1., 1.5, 2., 2.5, 3., 3.5) for r in range(200)) for row in rows])
    t = a.groupby(["win_s", "beta"]).agg(sd_error=("sd", "mean"), raw_qss=("raw_qss", "mean")).reset_index()
    t["raw_predicted"] = 1 - t.groupby("win_s").sd_error.transform("mean") / t.beta
    t.to_csv("results/theory_raw_index.csv", index=False); print(t.round(3).to_string())
    s = pd.DataFrame(run(delayed(split)(b, d, r) for b in (1., 2., 3.) for d in (0, .05, .1, .2, .3) for r in range(100)))
    v = s.groupby("drift").mean().drop(columns="beta").reset_index()
    v["excess_predicted"] = .5 * np.log2(1 + v.drift ** 2 / v.var_error)
    v.to_csv("results/theory_variance_split.csv", index=False); print(v.round(4).to_string())
    kinds = ["steady", "loudness changes, same slope", "10 Hz rhythm comes and goes (left out of fit)",
             "steady 5 Hz rhythm (inside fit)", "5 Hz rhythm comes and goes (inside fit)", "heavy-tailed but steady"]
    q = pd.DataFrame(run(delayed(assumption)(k, r) for k in kinds for r in range(300)))
    q = q.groupby("kind", sort=False).mean().reset_index(); q.to_csv("results/theory_assumptions.csv", index=False)
    print(q.round(3).to_string())


if __name__ == "__main__":
    main()
