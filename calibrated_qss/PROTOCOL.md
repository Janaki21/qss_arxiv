# Protocol, fixed before any data were downloaded for this study

Already seen: the 3-person pilot in `results/pilot_3_subjects/` (people 00, 01, 02), which suggested the sleep
prediction. Those people are excluded. The git history shows when this file was fixed; later changes
are listed under "Amendments" with reasons.

## Index
`excess = log2( sd(b) / sd(b) of a stationary signal with the same spectrum )`, as in `qss.py` and THEORY.md.
5-minute segments, 10-s windows without overlap, 2-30 Hz straight-line fit leaving out 7-16 Hz, 100
phase-randomised surrogates per segment. Lower = steadier. **PROPOSED** as the measure of QSS stability.

## Primary tests (two, one per dataset, alpha 0.05 each)
1. **Sleep** (Sleep-EDF Cassette, Fpz-Cz). Friedman test on excess across Wake, N2, N3 and REM. One value per
   person: the mean over that person's usable segments, both nights together.
   Prediction: N3 has the lowest excess.
   Planned follow-up: N3 vs Wake, N3 vs N2, N3 vs REM; two-sided Wilcoxon signed-rank, Holm-corrected.
2. **Meditation** (OpenNeuro ds003969, channel Cz). In meditators: mean excess in med1breath and med2, minus mean
   excess in think1 and think2. One value per person, two-sided Wilcoxon signed-rank.
   Prediction: below zero (steadier in meditation).

Raw QSS is reported beside excess, never instead of it.

## Secondary (all PROPOSED; labelled secondary in every report)
- Meditation-minus-thinking difference, meditators vs controls (two-sided Mann-Whitney).
- **Temporal coherence** = `lag1_excess`: lag-1 autocorrelation of b(t) in non-overlapping windows, minus the mean of
  its surrogates. Only neighbouring pairs in which both windows are clean count.
- **Structured noise** = `peak_excess`: the largest height of the segment's log10 spectrum above its straight-line fit,
  3-30 Hz, minus the mean of the same quantity in 100 simulated power-law signals with the same exponent and
  no peaks. A curved background also raises this; it is not proof of a rhythm.
- Each goes through the same tests as excess. Agreement: do they rank the states alike, and what is the
  within-person Spearman correlation between them across segments?

## Exclusions
- Sleep people 00, 01 and 02.
- Segments: 5 uninterrupted minutes of one stage (sleep), or successive 5-minute pieces of one task from its start
  (meditation).
- Windows (`artifacts.py`), thresholds chosen in simulation only. A 10-s window is rejected if any holds:
  - peak-to-peak amplitude above **3 x** the segment's median window;
  - peak-to-peak amplitude above **500 microvolts**;
  - 35-45 Hz (muscle) power above **1.5 x** the segment's median window, measured before any low-pass filter.
- A segment is used only if at least **2/3** of its windows are kept. Real and surrogate values use the same windows.
  Before surrogates are made, rejected windows are filled with mirrored clean signal, which is never analysed.
- A person enters a paired or repeated test only with at least one usable segment in every state compared.
- No person is excluded for their result. Files that cannot be read are listed.

## Preprocessing
- Sleep: 100 Hz as recorded, 0.5-35 Hz filter, N3 = stages 3 and 4, 30 minutes of wake kept either side of sleep.
- Meditation: sampling rate, groups and durations read from the dataset's own files. Reference: mean of the two mastoid
  or earlobe channels if the dataset's files identify them; otherwise the average of all scalp EEG channels. 0.5 Hz
  high-pass, then resampled to 256 Hz. "Meditators" = every group that is not the control group.

## Validation of artifact rejection (simulation; must pass before data are used)
Rule: in steady signals after rejection, 3-7% false positives, with and without added movement.
- **Version 1 (muscle threshold 2.0 x) failed**: 7.5% with weak muscle bursts
  (`results/artifact_simulation_v1_ratio2.0_summary.csv`).
- The threshold was tightened on development seeds; 1.5 x was the mildest value tried that worked.
- **Version 2 (1.5 x), one validation run on an unused seed, passed**: 5.6% clean, 4.4% movement, 5.6% weak muscle.
  Without rejection, movement gives 99.9% (`results/artifact_simulation_summary.csv`).
- Known cost: strongly drifting signals (drift 0.3) lose 41% of segments, because real change can look like an
  artifact. The bias is towards "steadier". So the share of usable segments per state is reported, and both primary
  tests are repeated without rejection.

## Robustness (both primary tests repeated; not used to choose a result)
5-s windows; 20-s windows; specparam (fixed mode, 2-30 Hz, up to 4 peaks, 20 surrogates because it is slow); a second
channel (Pz-Oz for sleep, Pz for meditation); no artifact rejection.

## How results are labelled
- **Supported**: primary test p < 0.05 with the effect in the predicted direction (sleep: also N3 lower than each
  other stage with Holm-corrected p < 0.05).
- **Not supported**: a significant effect in the other direction, or, for sleep, another stage significantly
  lower than N3.
- **Unclear**: anything else, including a null result.

These labels are about stability of the EEG exponent, not about consciousness itself.

## Amendments
1. **Before any EEG was analysed.** Sleep-EDF is fetched from PhysioNet's own AWS mirror (`data.py --mirror`), because the
   main server ran at about 0.2 MB/s. Every file is checked against the SHA-1 list shipped with MNE.
2. **Before any EEG was analysed.** The ds003969 files identify only one mastoid channel (a note on sub-031 names EXG6), so
   the fallback applies: average scalp reference. The participant notes report noisy electrodes, which would leak into
   every channel through the average. So, per file, a scalp channel is left out of the reference if its log10 sd is more
   than 5 robust sd (1.4826 x MAD) from the median channel. If Cz (or Pz for the second-channel test) is itself left out,
   that file is not used for that channel and is listed.
3. **Before any EEG was analysed.** `participants.tsv` has a group "tm" that `participants.json` does not describe. It is not
   the control group and its members report years of practice, so by the rule above they count as meditators.
   Controls did breath counting in both meditation tasks (dataset README).
