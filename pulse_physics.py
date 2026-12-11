"""
pulse_physics.py: detector-physics analysis of the raw MJD waveforms and of the
classifier score (Part 10a of the DSC 291 final project).

In a p-type point-contact (PPC) Ge detector the signal is the charge induced by
drifting holes (Shockley-Ramo theorem). A single-site event (SSE: 0vbb, DEP) gives
one sharp current spike when its hole cloud reaches the point contact; a multi-site
event (MSE: Compton scatters, SEP) gives several smaller, time-shifted spikes. This
module builds the standard physics discriminant A/E (maximum current / energy) from
the raw waveforms, corrects it for preamplifier decay and hole-cloud spreading
(drift time), and compares it with the classifier score.

Stand-alone, importable version of ``DSC_291_Final_project_Ethan_CarrierPhysics.ipynb``
Part 10a; the numerical methods are unchanged.

Quick start
-----------
>>> import pulse_physics as pp
>>> ana = pp.PulseShapeAnalysis.from_files()       # loads data, computes all features (~10 s)
>>> ana.reproduce_main_cut()                        # TPR 0.998, FPR 0.044
>>> ana.roc_table()                                 # SEP survival at 90 % DEP acceptance
>>> fig = pp.plot_summary(ana)                      # 2x2 evidence figure
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.stats import spearmanr

__all__ = [
    "DT_NS", "CAL", "COLORS", "load_inputs", "preamp_tau", "pole_zero", "pulse_features",
    "compute_features", "peak_windows", "corrected_eff", "continuum_mask", "drift_correction",
    "aligned_current", "subtracted_mean_pulse", "subtracted_hist", "weighted_quantile",
    "roc_curve", "score_correlations", "slow_cluster", "PulseShapeAnalysis",
    "plot_current_pulses", "plot_drift_correction", "plot_aoe_distributions",
    "plot_score_vs_aoe", "plot_roc", "plot_summary",
]

DT_NS = 10.0  # sampling interval: 3800 samples = 38 us
#: calibration-peak fits from Part 2-3 of the main notebook (cells "Mean/Sigma A/B")
CAL = dict(mu_A=1591.8569, sigma_A=1.8330, mu_B=2102.6021, sigma_B=2.8198, tau_sb=2 / 7, threshold=0.5)
GAMMA_LINES = [583.2, 727.3, 785.4, 860.6, 1592.5, 1620.5, 2103.5, 2614.5]
COLORS = dict(dep="#257de0", sep="#f47230", third="#00b894", score="#222222", raw="#9a9a9a", qbb="#6a4ce2")


# --------------------------------------------------------------------------- inputs
def load_inputs(pred_path="final_project_predictions_combined.npy", idx_path="final_cohort_indices.npz",
                wf_path="../DSC291_Midterm_Student_Release/final_project_waveform.npy"):
    """Return ``(score, energy, sample, waveforms)``.

    ``sample`` is an object array with 'A', 'B', 'C' or 'Target' per event;
    ``waveforms`` is memory-mapped (35000 x 3800, float16)."""
    score, energy = np.load(pred_path)
    W = np.load(wf_path, mmap_mode="r")
    sample = np.full(W.shape[0], "", dtype=object)
    with np.load(idx_path) as ix:
        for k in ix.files:
            sample[ix[k]] = k
    return score, energy, sample, W


# --------------------------------------------------------------------------- waveform processing
def preamp_tau(W, n=2000):
    """Preamplifier RC decay time (in samples), from the log-slope of the waveform tails."""
    x = np.asarray(W[:n], float)
    x -= x[:, :800].mean(1, keepdims=True)
    ok = x[:, 1100:1300].mean(1) > 50
    t = np.arange(2000, 3700)
    slopes = np.polyfit(t, np.log(np.clip(x[ok, 2000:3700], 1e-3, None)).T, 1)[0]
    return -1 / np.median(slopes)


def pole_zero(x, tau):
    """Undo the exp(-t/tau) preamplifier decay: returns the collected charge Q(t) (flat top)."""
    return np.cumsum(lfilter([1, -np.exp(-1 / tau)], [1], x, axis=1), axis=1)


def pulse_features(W, idx, tau, smooth=5.0):
    """Pulse-shape features for waveforms ``W[idx]``.

    Baseline (first 800 samples) -> pole-zero -> E = median flat top (samples 2000-3500)
    -> I(t) = derivative after Gaussian smoothing (``smooth`` samples) ->
    A/E = max I / E, drift = t(2 %) -> t(50 %), rise = t(10 %) -> t(90 %), current FWHM.
    Times in ns."""
    x = np.asarray(W[idx], float)
    x -= x[:, :800].mean(1, keepdims=True)
    q = pole_zero(x, tau)
    amp = np.median(q[:, 2000:3500], 1)
    qs = gaussian_filter1d(q, smooth, axis=1)
    cur = np.diff(qs, axis=1)[:, :1800]
    A = cur.max(1)

    def t_frac(f):
        m = qs[:, :1800] >= f * amp[:, None]
        return np.where(m.any(1), m.argmax(1), -1)

    t02, t10, t50, t90 = (t_frac(f) for f in (0.02, 0.10, 0.50, 0.90))
    half = cur >= A[:, None] / 2
    fwhm = (1799 - half[:, ::-1].argmax(1)) - half.argmax(1)
    return dict(amp=amp, AoE=A / np.maximum(amp, 1), drift=(t50 - t02) * DT_NS,
                rise=(t90 - t10) * DT_NS, Ifwhm=fwhm * DT_NS)


def compute_features(W, tau=None, chunk=2500, smooth=5.0):
    """``pulse_features`` for every waveform, in chunks. Returns ``(features, tau)``."""
    tau = preamp_tau(W) if tau is None else tau
    n = W.shape[0]
    feat = {k: np.empty(n) for k in ("amp", "AoE", "drift", "rise", "Ifwhm")}
    for s in range(0, n, chunk):
        for k, v in pulse_features(W, slice(s, s + chunk), tau, smooth).items():
            feat[k][s:s + chunk] = v
    return feat, tau


# --------------------------------------------------------------------------- selections
def peak_windows(energy, sample, name, mu, sigma):
    """Peak window |E - mu| <= 2 sigma and sidebands 3-10 sigma, as in Part 2-3."""
    g = sample == name
    d = np.abs(energy - mu)
    return g & (d <= 2 * sigma), g & (d >= 3 * sigma) & (d <= 10 * sigma)


def corrected_eff(passed, pk, sb, tau_sb=CAL["tau_sb"]):
    """Sideband-subtracted pass fraction (the main notebook's TPR / FPR estimator)."""
    return (np.sum(pk & passed) - tau_sb * np.sum(sb & passed)) / (pk.sum() - tau_sb * sb.sum())


def continuum_mask(energy, sample, lo=900.0, hi=2500.0, veto=8.0, lines=GAMMA_LINES):
    """Compton-continuum events of A+B+C between lo and hi keV, +-veto keV around each line removed.
    Target is never included."""
    abc = np.isin(sample, ["A", "B", "C"])
    near = np.any([np.abs(energy - l) < veto for l in lines], 0)
    return abc & (energy > lo) & (energy < hi) & ~near


def drift_correction(aoe_raw, drift, cont, edges=np.arange(200, 800, 50), q=90):
    """Fit the q-th percentile of continuum A/E (the SSE band edge) vs drift time with a
    straight line; return ``(aoe_corrected, fit_coeffs, bin_centres, band)``.
    Physics: farther-drifting hole clouds spread (diffusion + self-repulsion) -> lower A."""
    cen = 0.5 * (edges[1:] + edges[:-1])
    band = np.array([np.percentile(aoe_raw[cont & (drift >= a) & (drift < b)], q) for a, b in zip(edges[:-1], edges[1:])])
    fit = np.polyfit(cen, band, 1)
    return aoe_raw / np.polyval(fit, np.clip(drift, edges[0], edges[-1])), fit, cen, band


# --------------------------------------------------------------------------- pulses and distributions
def aligned_current(W, idx, tau, half_width=60, smooth=5.0):
    """Current pulses normalised to unit charge and aligned at t50 (``2*half_width`` samples)."""
    x = np.asarray(W[np.sort(idx)], float)
    x -= x[:, :800].mean(1, keepdims=True)
    q = pole_zero(x, tau)
    q /= np.median(q[:, 2000:3500], 1)[:, None]
    cur = np.diff(gaussian_filter1d(q, smooth, axis=1), axis=1)
    t50 = (q[:, :1800] >= 0.5).argmax(1)
    return np.array([c[t - half_width:t + half_width] for c, t in zip(cur, t50)])


def subtracted_mean_pulse(W, pk, sb, tau, tau_sb=CAL["tau_sb"]):
    """Sideband-subtracted mean current pulse; returns ``(mean_pulse, peak_window_pulses)``."""
    cp, cs = aligned_current(W, np.where(pk)[0], tau), aligned_current(W, np.where(sb)[0], tau)
    return (cp.sum(0) - tau_sb * cs.sum(0)) / (len(cp) - tau_sb * len(cs)), cp


def subtracted_hist(v, pk, sb, bins, tau_sb=CAL["tau_sb"]):
    """Sideband-subtracted, unit-normalised histogram and its errors."""
    hp, _ = np.histogram(v[pk], bins)
    hs, _ = np.histogram(v[sb], bins)
    h = hp - tau_sb * hs
    return h / h.sum(), np.sqrt(hp + tau_sb ** 2 * hs) / h.sum()


def weighted_quantile(v, pk, sb, q, tau_sb=CAL["tau_sb"]):
    """Quantile of the sideband-subtracted distribution (weights +1 / -tau)."""
    vals = np.r_[v[pk], v[sb]]
    w = np.r_[np.ones(pk.sum()), -tau_sb * np.ones(sb.sum())]
    o = np.argsort(vals)
    c = np.cumsum(w[o])
    c /= c[-1]
    return vals[o][np.searchsorted(c, q)]


def roc_curve(v, pk_sig, sb_sig, pk_bkg, sb_bkg, n=401):
    """Sideband-corrected ROC: returns ``(FPR, TPR, cuts)`` for cuts v >= c."""
    cuts = np.quantile(v[pk_sig | pk_bkg], np.linspace(0, 1, n))
    return (np.array([corrected_eff(v >= c, pk_bkg, sb_bkg) for c in cuts]),
            np.array([corrected_eff(v >= c, pk_sig, sb_sig) for c in cuts]), cuts)


def score_correlations(score, features, masks):
    """Spearman rho between the score and each feature, for each mask.
    ``features``: {name: array}; ``masks``: {name: bool array}. Returns nested dict."""
    return {f: {m: spearmanr(score[mk], v[mk]).statistic for m, mk in masks.items()} for f, v in features.items()}


def slow_cluster(aoe, score, cont, lo=0.70, hi=0.82, threshold=CAL["threshold"]):
    """Continuum events with low corrected A/E that the classifier still accepts:
    single-site pulses from slower detectors (one broad spike)."""
    return cont & (aoe > lo) & (aoe < hi) & (score >= threshold)


# --------------------------------------------------------------------------- convenience class
@dataclass
class PulseShapeAnalysis:
    """Holds the inputs, features and selections of the Part 10a analysis."""
    score: np.ndarray
    energy: np.ndarray
    sample: np.ndarray
    W: np.ndarray
    cal: dict = field(default_factory=lambda: dict(CAL))

    def __post_init__(self):
        c = self.cal
        self.feat, self.tau = compute_features(self.W)
        self.pk_A, self.sb_A = peak_windows(self.energy, self.sample, "A", c["mu_A"], c["sigma_A"])
        self.pk_B, self.sb_B = peak_windows(self.energy, self.sample, "B", c["mu_B"], c["sigma_B"])
        self.cont = continuum_mask(self.energy, self.sample)
        self.aoe_raw = self.feat["AoE"]
        self.drift = self.feat["drift"]
        self.aoe, self.drift_fit, self.drift_cen, self.drift_band = drift_correction(self.aoe_raw, self.drift, self.cont)
        self.passed = self.score >= c["threshold"]

    @classmethod
    def from_files(cls, **paths):
        return cls(*load_inputs(**paths))

    # --- numbers ---------------------------------------------------------
    def reproduce_main_cut(self, verbose=True):
        tpr = corrected_eff(self.passed, self.pk_A, self.sb_A)
        fpr = corrected_eff(self.passed, self.pk_B, self.sb_B)
        if verbose:
            print(f"score >= {self.cal['threshold']}: TPR (DEP) = {tpr:.4f}, FPR (SEP) = {fpr:.4f}; "
                  f"preamp tau = {self.tau * DT_NS / 1000:.1f} us")
        return tpr, fpr

    def roc(self, v):
        return roc_curve(v, self.pk_A, self.sb_A, self.pk_B, self.sb_B)

    def roc_table(self, tpr_target=0.90, verbose=True):
        out = {}
        for name, v in (("classifier score", self.score), ("A/E drift-corrected", self.aoe), ("A/E raw", self.aoe_raw)):
            F, T, _ = self.roc(v)
            out[name] = F[np.argmin(np.abs(T - tpr_target))]
        if verbose:
            print(f"SEP survival at {100 * tpr_target:.0f}% DEP acceptance:")
            for k, v in out.items():
                print(f"  {k:22s} {v:.3f}")
        return out

    def aoe_quantiles(self, qs=(0.1, 0.5, 0.9)):
        return {"DEP": [weighted_quantile(self.aoe, self.pk_A, self.sb_A, q) for q in qs],
                "SEP": [weighted_quantile(self.aoe, self.pk_B, self.sb_B, q) for q in qs]}

    def correlations(self, verbose=True):
        f = {"A/E (drift-corrected)": self.aoe, "A/E (raw)": self.aoe_raw, "10-90% rise time": self.feat["rise"],
             "current FWHM": self.feat["Ifwhm"], "drift time": self.drift}
        res = score_correlations(self.score, f, {"continuum": self.cont, "DEP+SEP": self.pk_A | self.pk_B})
        if verbose:
            print(f"{'feature':24s} {'rho continuum':>14s} {'rho DEP+SEP':>12s}")
            for k, v in res.items():
                print(f"{k:24s} {v['continuum']:14.2f} {v['DEP+SEP']:12.2f}")
        return res

    def logit_r2(self):
        """R^2 of logit(score) regressed linearly on the physics features (continuum)."""
        m = self.cont
        s = np.clip(self.score[m], 1e-4, 1 - 1e-4)
        y = np.log(s / (1 - s))
        X = np.c_[np.ones(m.sum()), self.aoe[m], self.feat["rise"][m], self.feat["Ifwhm"][m], self.drift[m]]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)

    def drift_dependence(self):
        """Spearman rho of raw and corrected A/E with drift time inside the DEP window."""
        return (spearmanr(self.drift[self.pk_A], self.aoe_raw[self.pk_A]).statistic,
                spearmanr(self.drift[self.pk_A], self.aoe[self.pk_A]).statistic)

    def energy_flatness(self, edges=np.arange(900, 2501, 200)):
        """Spread (%) of the corrected SSE band (90th percentile) across energy bins."""
        band = [np.percentile(self.aoe[self.cont & (self.energy >= a) & (self.energy < b)], 90)
                for a, b in zip(edges[:-1], edges[1:])]
        return 100 * (max(band) - min(band)) / np.mean(band)

    def slow_cluster_summary(self, verbose=True):
        m = slow_cluster(self.aoe, self.score, self.cont, threshold=self.cal["threshold"])
        ref = self.cont & (self.aoe > 0.95) & self.passed
        rows = {nm: (np.median(v[m]), np.percentile(v[m], 10), np.percentile(v[m], 90), np.median(v[ref]))
                for nm, v in (("rise 10-90 (ns)", self.feat["rise"]), ("current FWHM (ns)", self.feat["Ifwhm"]),
                              ("raw A/E", self.aoe_raw), ("drift time (ns)", self.drift))}
        if verbose:
            print(f"slow cluster: {m.sum()} events ({100 * m.sum() / self.cont.sum():.1f}% of the continuum)")
            for k, (md, lo, hi, r) in rows.items():
                print(f"  {k:18s} {md:8.3f} [{lo:.3f}, {hi:.3f}]   main SSE band {r:.3f}")
        return m, rows


# --------------------------------------------------------------------------- plots
def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def plot_current_pulses(ana, axs=None):
    """(a) sideband-subtracted mean current pulse, DEP vs SEP; (b) one DEP and one SEP event."""
    import matplotlib.pyplot as plt
    if axs is None:
        _, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    I_dep, cp_dep = subtracted_mean_pulse(ana.W, ana.pk_A, ana.sb_A, ana.tau)
    I_sep, cp_sep = subtracted_mean_pulse(ana.W, ana.pk_B, ana.sb_B, ana.tau)
    tt = np.arange(-60, 60) * DT_NS
    axs[0].plot(tt, I_dep, color=COLORS["dep"], lw=2, label=f"DEP 1592 keV, A (n={ana.pk_A.sum()})")
    axs[0].plot(tt, I_sep, color=COLORS["sep"], lw=2, label=f"SEP 2103 keV, B (n={ana.pk_B.sum()})")
    axs[0].set(title="mean current pulse, sideband-subtracted")
    a_dep = ana.aoe_raw[np.sort(np.where(ana.pk_A)[0])]
    a_sep = ana.aoe_raw[np.sort(np.where(ana.pk_B)[0])]
    axs[1].plot(tt, cp_dep[np.argmax(a_dep)], color=COLORS["dep"], lw=1.6, label="DEP event: one spike")
    axs[1].plot(tt, cp_sep[np.argmin(a_sep)], color=COLORS["sep"], lw=1.6, label="SEP event: several spikes")
    axs[1].set(title="single events")
    for a in axs:
        a.set(xlabel="time from t50 (ns)", ylabel="current / charge (per 10 ns)")
        a.legend(frameon=False, fontsize=8, loc="upper left")
        _clean(a)
    axs[0].figure.tight_layout()
    return axs[0].figure, dict(I_dep=I_dep, I_sep=I_sep)


def plot_drift_correction(ana, axs=None):
    """A/E vs drift time with the SSE-band fit, and SSE-band position vs energy."""
    import matplotlib.pyplot as plt
    if axs is None:
        _, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    m = ana.cont & (ana.drift > 150) & (ana.drift < 850)
    axs[0].hexbin(ana.drift[m], ana.aoe_raw[m], gridsize=45, cmap="Blues", mincnt=1, extent=(150, 850, 0.03, 0.06))
    axs[0].plot(ana.drift_cen, ana.drift_band, "o", color=COLORS["score"], label="90th percentile (SSE band)")
    axs[0].plot(ana.drift_cen, np.polyval(ana.drift_fit, ana.drift_cen), color=COLORS["sep"], lw=2, label="linear fit")
    axs[0].set(xlabel="drift time t2→t50 (ns)", ylabel="raw A/E", title="continuum events (A+B+C)")
    axs[0].legend(frameon=False, fontsize=8)
    eb = np.arange(900, 2501, 200)
    ec = 0.5 * (eb[1:] + eb[:-1])
    for v, lab, c in ((ana.aoe_raw / np.median(ana.aoe_raw[ana.cont]), "raw A/E (scaled)", COLORS["raw"]),
                      (ana.aoe, "drift-corrected A/E", COLORS["dep"])):
        axs[1].plot(ec, [np.percentile(v[ana.cont & (ana.energy >= a) & (ana.energy < b)], 90)
                         for a, b in zip(eb[:-1], eb[1:])], "o-", color=c, label=lab)
    axs[1].axvline(2039, color=COLORS["qbb"], ls=":", lw=1)
    axs[1].set(xlabel="regression energy (keV)", ylabel="90th percentile", title="SSE band position vs energy")
    axs[1].legend(frameon=False, fontsize=8)
    for a in axs:
        _clean(a)
    axs[0].figure.tight_layout()
    return axs[0].figure


def plot_aoe_distributions(ana, ax=None, bins=np.linspace(0.6, 1.2, 31)):
    """Sideband-subtracted drift-corrected A/E of the DEP and SEP."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 3.8))
    bc = 0.5 * (bins[1:] + bins[:-1])
    for pk, sb, lab, c in ((ana.pk_A, ana.sb_A, "DEP 1592 keV (A): single-site", COLORS["dep"]),
                           (ana.pk_B, ana.sb_B, "SEP 2103 keV (B): multi-site", COLORS["sep"])):
        h, e = subtracted_hist(ana.aoe, pk, sb, bins)
        ax.step(bc, h, where="mid", color=c, lw=2, label=lab)
        ax.errorbar(bc, h, e, fmt="none", ecolor=c, alpha=0.5, lw=1)
    ax.set(xlabel="drift-corrected A/E", ylabel="fraction of peak events")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _clean(ax).figure.tight_layout()
    return ax.figure


def plot_score_vs_aoe(ana, axs=None):
    """Score vs corrected A/E (continuum density + DEP / SEP points) and pass fraction vs A/E."""
    import matplotlib.pyplot as plt
    if axs is None:
        _, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    c = ana.cont
    axs[0].hexbin(ana.aoe[c], ana.score[c], gridsize=40, cmap="Greys", mincnt=1, bins="log", extent=(0.6, 1.2, 0, 1))
    axs[0].scatter(ana.aoe[ana.pk_A], ana.score[ana.pk_A], s=12, color=COLORS["dep"], label="DEP window (A)", zorder=3)
    axs[0].scatter(ana.aoe[ana.pk_B], ana.score[ana.pk_B], s=12, color=COLORS["sep"], label="SEP window (B)", zorder=3)
    axs[0].axhline(ana.cal["threshold"], color=COLORS["score"], ls="--", lw=1)
    axs[0].set(xlabel="drift-corrected A/E", ylabel="classifier score", xlim=(0.6, 1.2), title="score vs A/E (grey: continuum)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    eb = np.linspace(0.6, 1.2, 13)
    ec = 0.5 * (eb[1:] + eb[:-1])
    pf, pe = [], []
    for a, b in zip(eb[:-1], eb[1:]):
        m = c & (ana.aoe >= a) & (ana.aoe < b)
        p = np.mean(ana.passed[m]) if m.sum() >= 5 else np.nan
        pf.append(p)
        pe.append(np.sqrt(p * (1 - p) / max(m.sum(), 1)))
    axs[1].errorbar(ec, pf, pe, fmt="o-", color=COLORS["dep"], capsize=2)
    axs[1].set(xlabel="drift-corrected A/E", ylabel="fraction with score ≥ 0.5", ylim=(0, 1.02),
               title="score-cut pass fraction vs A/E (continuum)")
    for a in axs:
        _clean(a)
    axs[0].figure.tight_layout()
    return axs[0].figure


def plot_roc(ana, ax=None):
    """Sideband-corrected ROC of score, corrected A/E and raw A/E (DEP = signal, SEP = background)."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.4))
    for name, v, c in (("classifier score", ana.score, COLORS["score"]),
                       ("A/E drift-corrected", ana.aoe, COLORS["dep"]), ("A/E raw", ana.aoe_raw, COLORS["raw"])):
        F, T, _ = ana.roc(v)
        ax.plot(F, T, color=c, lw=2, label=name)
    tpr, fpr = ana.reproduce_main_cut(verbose=False)
    ax.scatter([fpr], [tpr], color=COLORS["sep"], zorder=4, label="main cut (score ≥ 0.5)")
    ax.plot([0, 1], [0, 1], ls=":", color="#bbbbbb")
    ax.set(xlabel="SEP survival (FPR)", ylabel="DEP acceptance (TPR)", xlim=(0, 1), ylim=(0, 1.05))
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _clean(ax).figure.tight_layout()
    return ax.figure


def plot_summary(ana):
    """2 x 2 evidence figure: mean pulses, single events, A/E distributions, ROC."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.2))
    plot_current_pulses(ana, axs[0])
    plot_aoe_distributions(ana, axs[1, 0])
    plot_roc(ana, axs[1, 1])
    titles = [axs[0, 0].get_title(), axs[0, 1].get_title(), "A/E separates the peaks", "ROC"]
    for a, t, s in zip(axs.flat, "abcd", titles):
        a.set_title("")
        a.set_title(f"({t}) {s}", loc="left", fontsize=10)
    fig.tight_layout()
    return fig
