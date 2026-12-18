# Rare Event Detection and Bayesian Inference for Neutrinoless Double-Beta Decay

## Overview

This project investigates the detection of rare signal events associated with neutrinoless double-beta decay (NLDBD) using machine learning, statistical modeling, and Bayesian inference.

Using data from the Majorana Demonstrator experiment and previously developed waveform classification and energy regression models, we construct a Bayesian mixture model to estimate an unknown number of planted NLDBD events within a background-dominated energy spectrum.

The project demonstrates how statistical inference can recover hidden physical quantities from indirect and noisy measurements.

## Research Objectives

- Distinguish signal-like events from background-like events using waveform classification.
- Estimate the expected NLDBD energy distribution through Gaussian calibration and linear interpolation.
- Construct a probabilistic mixture model accounting for multiple background components.
- Estimate unknown event yields using Markov Chain Monte Carlo (MCMC).
- Quantify statistical uncertainty and assess experimental sensitivity.

## Dataset

The analysis uses classification scores and reconstructed energy predictions for 35,000 detector waveforms.

The data are divided into four samples:

- **Sample A:** Reference component containing a signal-enriched calibration peak at 1592 keV.
- **Sample B:** Reference component containing a background-enriched calibration peak at 2103 keV.
- **Sample C:** Additional background reference component.
- **Target:** A mixture of Samples A, B, and C with an unknown number of planted NLDBD events.

## Methodology

### 1. Energy Calibration and Signal Modeling

- Applied Gaussian fitting with a constant background component to known calibration peaks.
- Improved the fitting procedure using bin-integrated Gaussian distributions and weighted least squares.
- Estimated parameter uncertainties from the covariance matrices of the fitted models.
- Constructed the expected NLDBD signal probability density function at 2039 keV through linear interpolation.

### 2. Background Subtraction and Threshold Optimization

- Implemented sideband subtraction to account for continuum background contributions underneath calibration peaks.
- Estimated the true positive rate (TPR) and false positive rate (FPR).
- Optimized the classification threshold using Youden's index.
- Constructed normalized energy templates and calculated component-specific selection efficiencies.

### 3. Bayesian Statistical Modeling

Constructed a four-component mixture model for the observed Target energy spectrum.

The expected event count in each energy bin is modeled as:

$$
\mu_i = \sum_{j \in \{A,B,C,\mathrm{NLDBD}\}}
\theta_j \epsilon_j P_{j,i}
$$

where:

- $\theta_j$ represents the unknown event yield of component $j$ before the classification cut.
- $\epsilon_j$ represents its selection efficiency.
- $P_{j,i}$ represents its probability of falling into energy bin $i$ after the classification cut.

A binned Poisson likelihood was combined with informative Gaussian priors and uniform priors to construct the joint posterior distribution.

### 4. Markov Chain Monte Carlo

Implemented the Metropolis-Hastings algorithm to estimate the joint posterior distribution of the four unknown event yields.

- Four independent Markov chains.
- 50,000 iterations per chain.
- 5,000 burn-in iterations per chain.
- 180,000 retained posterior samples.

Convergence was assessed using trace plots, acceptance rates, R-hat, effective sample size (ESS), and Monte Carlo standard error (MCSE).

## Results

### Signal Calibration and Classification

| Metric | Result |
|---|---:|
| Waveform classification ROC-AUC | 0.9585 |
| Energy reconstruction RMSE | 6.733 keV |
| Estimated NLDBD peak position | 2038.63 ± 0.30 keV |
| Estimated NLDBD peak width | 2.70 ± 0.27 keV |
| Optimal classification threshold | 0.50 |
| Sideband-corrected TPR | 0.998 |
| Sideband-corrected FPR | 0.044 |

### Bayesian Parameter Estimation

| Component | Posterior Mean | Posterior SD |
|---|---:|---:|
| Sample A | 1337 | 59 |
| Sample B | 849 | 215 |
| Sample C | 876 | 81 |
| NLDBD | 8.20 | 3.84 |

All four parameters achieved R-hat values below 1.003 and bulk effective sample sizes above 1,700, supporting satisfactory MCMC convergence.

### Additional Collaborative Results

The subsequent group analysis extended the Bayesian model to estimate credible upper limits, experimental sensitivity, and discovery significance.

| Metric | Result |
|---|---:|
| 90% credible upper limit | 13.29 events |
| Expected experimental sensitivity | 5.29 ± 0.08 events |
| Estimated signal significance | Approximately 2.5σ |

These results characterize a planted rare signal in a simplified experimental analysis and do not constitute a physical discovery of NLDBD.

## Personal Contributions

My primary contributions focused on developing and implementing the statistical inference pipeline, from initial energy spectrum analysis through Bayesian posterior sampling and convergence diagnostics.

Specifically:

- Energy spectrum construction and exploratory analysis.
- Gaussian peak fitting and calibration uncertainty estimation.
- NLDBD signal modeling through linear interpolation.
- Sideband subtraction and classification threshold optimization.
- Energy template construction and selection efficiency estimation.
- Bayesian mixture modeling with a binned Poisson likelihood.
- Metropolis-Hastings MCMC implementation.
- Posterior parameter estimation and convergence diagnostics.

These contributions correspond primarily to Sections 3.1–3.5 of the original project report.

## Future Research Directions

Potential extensions to the original analysis include:

- Quantifying uncertainties in TPR and FPR estimates.
- Performing posterior predictive checks and goodness-of-fit analysis.
- Propagating calibration and selection efficiency uncertainties into the Bayesian model.
- Investigating hierarchical Bayesian modeling.
- Comparing MCMC with alternative statistical inference methods.
- Evaluating robustness to prior distributions and model assumptions.

## Tools and Technologies

- Python
- NumPy
- SciPy
- Matplotlib
- ArviZ
- Bayesian Statistics
- Monte Carlo Methods
- Numerical Optimization

## Authors and Acknowledgments

This project was originally developed collaboratively for DSC 291 at the University of California, San Diego, in Fall 2026.

**Authors:** Li Yu Tang, Ethan Spraggon, and Eric Oberholtz.

[Original Project Repository](https://github.com/espraggo/DSC_291_Physics_FInal_Project)

This repository is a fork of the original collaborative project, maintained to document my contributions and explore further statistical research directions.
