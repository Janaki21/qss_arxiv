# Theory: what the stability of the aperiodic exponent can and cannot show

Every number below is produced by `theory_check.py` or `simulate_artifacts.py` and stored in `results/`.
Definitions marked **PROPOSED** are ours and need Prof. Roy's approval.

## 1. The exponent series b(t)
Cut a 5-minute segment into T = 30 windows of 10 s that do not overlap. In window t, estimate the power
spectrum (Welch, 2-s Hann pieces) and fit a straight line to log10 power against log10 frequency over
2-30 Hz, leaving out 7-16 Hz (alpha and spindles). **b(t)** is minus the slope of that line.

**PROPOSED:** b(t) is the state variable whose steadiness stands for quasi-steady-state (QSS) stability.

## 2. The variance of b(t) has two parts
Write b(t) = beta(t) + e(t): beta(t) is the brain's true exponent in window t and e(t) is the error of
estimating it from 10 s of signal. Then

    var b = var beta + var e + 2 cov(beta, e)

If the size of the error does not depend on beta, the covariance is zero on average, so

    var b = (true change) + (estimation error)

Even a perfectly steady brain therefore gives var b > 0.

**Check** (`results/theory_variance_split.csv`): with true drift of 0.1 the total is 0.0195 = 0.0102 (true)
+ 0.0093 (error) + 0.0000 (covariance). The covariance term is at most 0.0014 at any drift tested.

## 3. Why the raw index depends on the mean exponent
The error of a log-power estimate depends on how much data went into it, not on how much power there is.
The slope is a fixed weighted sum of log powers, so sd(e) = c, a constant set by window length, fit range
and spectral method. For a steady signal

    raw QSS = 1 - sd(b)/mean(b) = 1 - c/beta

This rises with beta although nothing about stability has changed.

**Check** (`results/theory_raw_index.csv`): with 10-s windows, sd(e) stays between 0.093 and 0.096 as beta goes
from 1.0 to 3.5, while the raw index of these equally steady signals goes from 0.905 to 0.973. The formula
matches to within 0.001. Longer windows shrink c: 0.145 (5 s), 0.095 (10 s), 0.064 (20 s) on average.
Raw values from different window lengths therefore cannot be compared.

## 4. The calibrated index
    excess = log2( sd(b) / sd(b) of a stationary signal with the same spectrum )

The stationary signal is made by randomising the Fourier phases of the segment; its sd is averaged over 100
such surrogates. From section 2,

    excess = 0.5 * log2( 1 + var beta / var e )

0 means as steady as estimation allows. +1 means twice the sd of a steady signal.

**Check** (`results/theory_variance_split.csv`):

| True drift, sd of beta | Predicted excess | Simulated excess |
|---|---|---|
| 0 | 0.000 | 0.005 |
| 0.05 | 0.173 | 0.177 |
| 0.1 | 0.526 | 0.536 |
| 0.2 | 1.219 | 1.199 |
| 0.3 | 1.744 | 1.719 |

**What this means for comparisons.** Excess compares true change with estimation error. It is comparable
across states only for the same window length, segment length and fit. It says how much the exponent changes,
not why.

## 5. Assumptions of the stationary null
The null is: *the segment is a stationary, linear, Gaussian process with this power spectrum.*

| Assumption | If it fails | Simulated excess | Called unsteady |
|---|---|---|---|
| All holds (steady signal) | - | -0.016 | 4.3% |
| Loudness is constant | Harmless if the slope is unchanged | -0.023 | 3.3% |
| Rhythms at 7-16 Hz are constant | Harmless: left out of the fit | -0.017 | 4.0% |
| Rhythms inside the fit range exist but are steady | Harmless: the null has them too | -0.024 | 5.0% |
| **Rhythms inside the fit range do not come and go** | **Excess rises although the background is steady** | **0.342** | **64.0%** |
| Amplitudes are Gaussian | Harmless in the case tested (heavy tails, steady) | -0.013 | 4.7% |

Source: `results/theory_assumptions.csv`.

So a positive excess means *the fitted spectral shape changed over time*. That can be a changing aperiodic
background or theta, beta or slow-wave activity that comes and goes. It is not proof of the first. The
specparam robustness test, which models peaks, is a partial check.

Three further limits:
- Slow drift within a segment widens the whole-segment spectrum, so the null is matched to the average
  spectrum, not to any single moment.
- Changes faster than one window are averaged away; changes slower than 5 minutes are not seen.
- Artifact rejection removes some real change too. With a true drift of 0.3, mean excess falls from 1.72 to
  the value shown for "drift 0.3, rejection" in `results/artifact_simulation_summary.csv`. The bias is towards
  "steadier", so rejection does not create unsteadiness.

## 6. What the framework adds, and what it does not
The mathematics above says nothing about consciousness. The link is an interpretation:
- **PROPOSED:** quasi-steady-state stability = low excess.
- **PROPOSED:** temporal coherence = lag-1 autocorrelation of b(t) beyond the same null (`lag1_excess`).
- **PROPOSED:** structured noise = spectral peaks above the aperiodic line, beyond peak-free simulated signals.

Support for a prediction would show that a state differs on one of these quantities. It would not measure
consciousness or Samadhi, or prove the framework.
