"""Steps 4-7: every test in PROTOCOL.md, written before the results were seen. Output: results/stats/."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, mannwhitneyu, rankdata, spearmanr, wilcoxon

STAGES = ["W", "N2", "N3", "REM"]
MEASURES = ["excess", "raw_qss", "lag1_excess", "peak_excess"]
OUT = Path("results/stats")
KIND = {"med1breath": "meditation", "med2": "meditation", "think1": "thinking", "think2": "thinking"}


def boot_ci(v, stat=np.median, n=5000):
    rng = np.random.default_rng(0); v = np.asarray(v)
    return np.percentile([stat(rng.choice(v, len(v))) for _ in range(n)], [2.5, 97.5])


def rank_biserial(d):
    d = d[d != 0]; r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def holm(p):
    p = np.asarray(p); order = np.argsort(p); out = np.empty(len(p)); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (len(p) - k) * p[i])); out[i] = run
    return out


def paired(d):
    lo, hi = boot_ci(d); s = wilcoxon(d)
    return dict(n=len(d), median_difference=np.median(d), ci_low=lo, ci_high=hi, share_below_zero=(d < 0).mean(),
                rank_biserial=rank_biserial(np.asarray(d)), wilcoxon_W=s.statistic, p=s.pvalue)


def sleep_tests(d):
    main, follow, per_all = [], [], []
    for (ver, m) in [(v, m) for v in d.version.unique() for m in MEASURES]:
        u = d[(d.version == ver) & d.usable]
        if u[m].notna().sum() == 0:
            continue
        per = u.groupby(["subject", "state"])[m].mean().unstack()
        per_all.append(per.stack().rename("value").reset_index().assign(version=ver, measure=m))
        w = per[STAGES].dropna(); f = friedmanchisquare(*w.T.to_numpy())
        main.append(dict(version=ver, measure=m, people=len(w), chi2=f.statistic, df=3, p=f.pvalue,
                         kendall_W=f.statistic / (len(w) * 3), **{f"mean_{s}": w[s].mean() for s in STAGES},
                         people_with_N3_lowest=(w.idxmin(axis=1) == "N3").mean(), people_with_N3_highest=(w.idxmax(axis=1) == "N3").mean()))
        rows = [dict(version=ver, measure=m, comparison=f"N3 - {s}") | paired(w["N3"] - w[s]) for s in ("W", "N2", "REM")]
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = q
        follow += rows
    return pd.DataFrame(main), pd.DataFrame(follow), pd.concat(per_all)


def meditation_tests(d):
    d = d.assign(kind=d.state.map(KIND), meditator=d.group.str.lower() != "ctr"); rows, between, per_all = [], [], []
    for (ver, m) in [(v, m) for v in d.version.unique() for m in MEASURES]:
        u = d[(d.version == ver) & d.usable]
        if u[m].notna().sum() == 0:
            continue
        per = u.groupby(["subject", "group", "meditator", "kind"])[m].mean().unstack().dropna().reset_index()
        per["difference"] = per.meditation - per.thinking
        per_all.append(per.assign(version=ver, measure=m))
        g = {k: v.difference.to_numpy() for k, v in per.groupby("meditator")}
        for k, name in ((True, "meditators"), (False, "controls")):
            q = per[per.meditator == k]
            rows.append(dict(version=ver, measure=m, group=name, mean_meditation=q.meditation.mean(), mean_thinking=q.thinking.mean()) | paired(g[k]))
        t = mannwhitneyu(g[True], g[False])
        between.append(dict(version=ver, measure=m, n_meditators=len(g[True]), n_controls=len(g[False]),
                            median_meditators=np.median(g[True]), median_controls=np.median(g[False]), U=t.statistic, p=t.pvalue))
    return pd.DataFrame(rows), pd.DataFrame(between), pd.concat(per_all)


def describe(d):
    a = d.groupby(["version", "state"]).agg(segments=("usable", "size"), usable_share=("usable", "mean"), kept_windows=("kept", "mean"))
    u = d[d.usable]
    b = u.groupby(["version", "state"]).agg(people=("subject", "nunique"), exponent=("exponent", "mean"),
                                            share_unsteady=("p_unsteady", lambda v: (v <= .05).mean()))
    return a.join(b).reset_index()


def agreement(d, name):
    """Within-person Spearman correlations across segments (main version), then tested across people."""
    u = d[(d.version == "main") & d.usable]; rows = []
    pairs = [("excess", "lag1_excess"), ("excess", "peak_excess"), ("lag1_excess", "peak_excess"),
             ("excess", "exponent"), ("raw_qss", "exponent"), ("excess", "raw_qss")]
    for a, b in pairs:
        r = [spearmanr(g[a], g[b]).statistic for _, g in u.dropna(subset=[a, b]).groupby("subject") if len(g) >= 6]
        r = np.array([v for v in r if np.isfinite(v)]); lo, hi = boot_ci(r, np.mean)
        rows.append(dict(dataset=name, a=a, b=b, people=len(r), mean_rho=r.mean(), ci_low=lo, ci_high=hi, p=wilcoxon(r).pvalue))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True); agree = []
    s = Path("results/sleep/segments.csv.gz"); m = Path("results/meditation/segments.csv.gz")
    if s.exists():
        d = pd.read_csv(s, dtype=dict(subject=str)); a, b, c = sleep_tests(d)
        a.to_csv(OUT / "sleep_friedman.csv", index=False); b.to_csv(OUT / "sleep_followup.csv", index=False)
        c.to_csv(OUT / "sleep_per_person.csv", index=False); describe(d).to_csv(OUT / "sleep_segments_by_state.csv", index=False)
        agree.append(agreement(d, "sleep"))
    if m.exists():
        d = pd.read_csv(m); a, b, c = meditation_tests(d)
        a.to_csv(OUT / "meditation_within.csv", index=False); b.to_csv(OUT / "meditation_between.csv", index=False)
        c.to_csv(OUT / "meditation_per_person.csv", index=False); describe(d).to_csv(OUT / "meditation_segments_by_state.csv", index=False)
        agree.append(agreement(d, "meditation"))
    pd.concat(agree).to_csv(OUT / "agreement.csv", index=False)


if __name__ == "__main__":
    main()
