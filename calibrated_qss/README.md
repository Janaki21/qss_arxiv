# Is the quasi-steady state real? A null-calibrated test of aperiodic stability in EEG

## Question
Roy's framework characterises states of consciousness partly by quasi-steady-state (QSS)
stability. We measured it as `QSS = 1 - sd(b)/mean(b)`, with b the aperiodic exponent in
successive windows. Does that index measure stability?

## Finding 1 (simulation): not by itself
For perfectly steady signals the raw index still follows the exponent (r = 0.90, 150 signals),
because sd(b) contains estimation error and dividing by mean(b) favours steep spectra.

## The calibrated index
`excess = log2( sd(b) / sd(b) of a stationary signal with the same spectrum )`

0 means as steady as estimation allows; larger means less steady. In simulation it is unrelated
to the exponent (r = -0.11), gives 5% false positives, and grows with true drift.

## Finding 2 (pilot: 3 people, 191 five-minute segments of Sleep-EDF; no inference possible)
| Stage | Raw QSS | Excess |
|---|---|---|
| Wake | 0.823 | 1.88 |
| REM | 0.867 | 1.56 |
| N2 | 0.888 | 1.60 |
| N3 | 0.954 | 0.69 |

N3 was the steadiest stage in all three people after calibration, as the framework predicts.
It was still less steady than a stationary signal. N1 had only 5 segments.

**Primary test for the full run:** Friedman test on `excess` across Wake, N2, N3 and REM, one value per person.

## Closest prior work
- Commun. Psychol. (2025), PMC12630853: time-resolved exponents in sleep; no per-estimate noise floor found.
- Wilson et al. (2022), *eLife*: SPRiNT, time-resolved spectral parameterisation.
- bioRxiv 2026.07.26.740811: static versus dynamic spectra; uses exponent variability as a stationarity check.

We did not find a stationary-null calibration of exponent stability across sleep stages. Recheck before submission.

## Run
```bash
./run_all.sh /path/to/sleep-edf     # folder with the Sleep-EDF Cassette files
```

## Limits
- Movement artefacts can raise wake variability; artefact rejection is needed before publication.
- This tests the stability part of the framework only, not structured noise, coherence or meditation.
- With 10-s windows and 5-s steps, neighbours share half their data, so the earlier tau values were
  partly built in. Windows here do not overlap.

## Bugs fixed in the original pipeline
- `synthetic_generator.py`: slow drift dominated the variance, so white noise hid the 1/f slope.
- `real_eeg.py`: averaging all channels after average referencing gave a zero signal; now uses Cz.
- `analysis.py`: sliding windows assumed 250 Hz; the PhysioNet data are 160 Hz.

The older files in `results/`, `figures/` and `paper_material/` predate these fixes. Do not cite them.
