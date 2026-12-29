"""Post hoc checks, NOT in PROTOCOL.md: written after the sleep results were seen. Label them so."""
from pathlib import Path
import mne
import numpy as np
import pandas as pd
from stats import STAGES, boot_ci, paired
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon


def main(out="results/exploratory"):
    Path(out).mkdir(parents=True, exist_ok=True)
    d = pd.read_csv("results/sleep/segments.csv.gz", dtype=dict(subject=str)); u = d[(d.version == "main") & d.usable]
    # 1. Within one stage, does excess still follow the exponent?
    rows = []
    for s in STAGES:
        for m in ("excess", "raw_qss"):
            r = np.array([spearmanr(g[m], g.exponent).statistic for _, g in u[u.state == s].groupby("subject") if len(g) >= 6])
            lo, hi = boot_ci(r, np.mean); rows.append(dict(state=s, measure=m, people=len(r), mean_rho=r.mean(), ci_low=lo, ci_high=hi, p=wilcoxon(r).pvalue))
    pd.DataFrame(rows).to_csv(f"{out}/within_stage_exponent.csv", index=False)
    # 2. N3 minus N2 using only segment pairs from one person with nearly the same exponent
    rows = []
    for sub, g in u.groupby("subject"):
        a, b = (g[g.state == s][["exponent", "excess"]].to_numpy() for s in ("N3", "N2")); used = set(); diff = []; gap = []
        for e, x in a:
            c = [(abs(e - f), k) for k, (f, _) in enumerate(b) if k not in used and abs(e - f) <= .15]
            if c:
                k = min(c)[1]; used.add(k); diff.append(x - b[k][1]); gap.append(e - b[k][0])
        if diff:
            rows.append(dict(subject=sub, pairs=len(diff), exponent_gap=np.mean(gap), difference=np.mean(diff)))
    r = pd.DataFrame(rows)
    pd.DataFrame([dict(comparison="N3 - N2, exponent matched within 0.15", segment_pairs=r.pairs.sum(), mean_exponent_gap=r.exponent_gap.mean())
                  | paired(r.difference)]).to_csv(f"{out}/exponent_matched.csv", index=False)
    # 3. Is any state as steady as its null?
    per = u.groupby(["subject", "state"]).excess.mean().unstack()[STAGES]
    pd.DataFrame([dict(state=s, people=per[s].notna().sum(), mean_excess=per[s].mean(), lowest_person=per[s].min(),
                       people_at_or_below_zero=int((per[s] <= 0).sum()), segments_below_zero=(u[u.state == s].excess < 0).mean(),
                       sd_ratio=2 ** per[s].mean(), p=wilcoxon(per[s].dropna()).pvalue) for s in STAGES]).to_csv(f"{out}/against_null.csv", index=False)
    # 4. Who is missing from the Friedman test?
    age = pd.read_csv(Path(mne.__file__).parent / "datasets/sleep_physionet/age_records.csv").groupby("subject").age.first()
    has = per.notna().all(axis=1); ages = pd.Series([age[int(s)] for s in per.index], index=per.index)
    pd.DataFrame([dict(group=n, people=int(k.sum()), median_age=ages[k].median(), min_age=ages[k].min(), max_age=ages[k].max(),
                       p_age=mannwhitneyu(ages[has], ages[~has]).pvalue) for n, k in (("in test", has), ("no usable N3 (or other stage)", ~has))]
                 ).to_csv(f"{out}/who_is_tested.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for f in sorted(Path(out).glob("*.csv")):
        print("\n" + f.name); print(pd.read_csv(f).round(4).to_string())


if __name__ == "__main__":
    main()
