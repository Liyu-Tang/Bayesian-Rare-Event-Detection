"""
decay_id.py: event -> decay-identity analysis for the DSC 291 / MJD final project.

Turns the regression model's reconstructed energies into a decay identity: which
radioactive decay (or detector process) produced each population of events.
This is a stand-alone, importable version of Part 9 of
``DSC_291_Final_project_Ethan_UL_Sensitivity.ipynb``. The numerical methods
are unchanged, so the module reproduces the notebook's numbers exactly.

Main entry points
-----------------
load_samples            energies and scores of A, B, C, Target
blind_peak_search       library-free peak finder (local significance scan)
identify_peaks          blind peaks + assignment to the 228Th chain
line_test               binned Poisson Gaussian-on-linear line fit, signed Z
alternative_source_scan signed Z of 16 lines from 9 other sources
escape_peak_check       FE - SEP and FE - DEP spacings (library-independent)
mixture_check           Target line areas vs sum_k theta_k y_k
qbb_counting_test       window-vs-sideband excess at Q_bb
plot_labeled_spectra    spectra with each blind peak labelled by its decay identity
plot_mixture_pulls      pulls of the mixture check
plot_decay_chain        228Th decay tree with each gamma line marked by the samples it appears in

Example
-------
>>> import decay_id as di
>>> samples, scores = di.load_samples()
>>> tables = {k: di.identify_peaks(e) for k, e in samples.items()}
>>> fig = di.plot_decay_chain(di.seen_from_tables(tables))
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import ndtr
from scipy.stats import chi2, norm, poisson

__all__ = [
    "TH228_LINES", "ALT_SOURCES", "CHECK_LINES", "COLORS", "SAMPLE_ORDER",
    "load_samples", "window_halfwidth", "blind_peak_search", "match_th228", "identify_peaks",
    "line_test", "alternative_source_scan", "escape_peak_check", "mixture_check",
    "qbb_counting_test", "seen_from_tables", "plot_labeled_spectra", "plot_mixture_pulls",
    "plot_decay_chain", "print_peak_table",
]

# --------------------------------------------------------------------------- constants
#: gamma lines (keV) of the 228Th chain and of the 2614.5 keV escape processes
TH228_LINES = {
    238.6: "Pb-212", 277.4: "Tl-208", 300.1: "Pb-212", 510.8: "Tl-208 + e+e- annihilation",
    583.2: "Tl-208", 727.3: "Bi-212", 785.4: "Bi-212", 860.6: "Tl-208",
    1592.5: "DEP of 2614.5 (Tl-208)", 1620.5: "Bi-212", 2103.5: "SEP of 2614.5 (Tl-208)",
    2614.5: "Tl-208",
}

#: strongest lines of nine other common sources; 228Ac marks *natural* thorium
ALT_SOURCES = {
    "Cs-137": [661.7], "Co-60": [1173.2, 1332.5], "K-40": [1460.8], "Na-22": [1274.5],
    "Ra-226 chain (Pb/Bi-214)": [351.9, 609.3, 1120.3, 1764.5], "Ba-133": [356.0],
    "Eu-152": [344.3, 1408.0], "U-235": [185.7],
    "Ac-228 (natural Th marker)": [338.3, 911.2, 969.0],
}

#: lines used for the Target-as-a-mixture test
CHECK_LINES = [238.6, 300.1, 510.8, 583.2, 727.3, 860.6, 1592.5, 1620.5, 2103.5, 2614.5]

SAMPLE_ORDER = ("A", "B", "C", "Target")
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "Target": "#191919"}
Q_BB = 2039.0


# --------------------------------------------------------------------------- data
def load_samples(pred_path="final_project_predictions_combined.npy", idx_path="final_cohort_indices.npz"):
    """Return ``(energies, scores)``: two dicts keyed A, B, C, Target.

    Row 0 of the prediction file is the classifier score, row 1 the regression energy (keV)."""
    pred = np.load(pred_path)
    energies, scores = {}, {}
    with np.load(idx_path) as ix:
        for k in SAMPLE_ORDER:
            scores[k], energies[k] = pred[:, ix[k]]
    return energies, scores


# --------------------------------------------------------------------------- peak search
def window_halfwidth(c):
    """Generic search half-width w(E) = 1.5 keV + 0.15 % E (not tuned to any line list)."""
    return 1.5 + 0.0015 * c


def blind_peak_search(e, lo=100.0, hi=2800.0, step=0.25, zmin=5.0, return_scan=False):
    """Library-free peak search.

    At each centre c (``step`` keV apart), compare the count in [c - w, c + w] with the
    mean of the two sidebands [c - 4w, c - 2w] and [c + 2w, c + 4w]:

        Z(c) = (n_win - b_side) / sqrt(1.5 b_side + 1)

    (1.5 b = variance of n - b with two half-weight sidebands; +1 regularises b = 0).
    Local maxima with Z > zmin are kept; maxima closer than 3w are merged.

    Returns a list of ``(centre_keV, Z)``; with ``return_scan`` also ``(centres, Z)``."""
    es = np.sort(np.asarray(e, float))
    cnt = lambda a, b: np.searchsorted(es, b) - np.searchsorted(es, a)
    cs = np.arange(lo, hi, step)
    Z = np.empty_like(cs)
    for j, c in enumerate(cs):
        w = window_halfwidth(c)
        n = cnt(c - w, c + w)
        b = 0.5 * (cnt(c - 4 * w, c - 2 * w) + cnt(c + 2 * w, c + 4 * w))
        Z[j] = (n - b) / np.sqrt(1.5 * b + 1)
    peaks = []
    for j in range(1, len(cs) - 1):
        if Z[j] > zmin and Z[j] >= Z[j - 1] and Z[j] > Z[j + 1]:
            if peaks and cs[j] - peaks[-1][0] < 3 * window_halfwidth(cs[j]):
                if Z[j] > peaks[-1][1]:
                    peaks[-1] = (cs[j], Z[j])
            else:
                peaks.append((cs[j], Z[j]))
    return (peaks, (cs, Z)) if return_scan else peaks


def match_th228(c, library=TH228_LINES):
    """Nearest library line if it lies within w(c) of the peak centre, else None."""
    L = min(library, key=lambda x: abs(x - c))
    return L if abs(L - c) < window_halfwidth(c) else None


def identify_peaks(e, library=TH228_LINES, **search_kw):
    """Blind peak search followed by assignment. Returns a list of dicts with
    keys ``centre``, ``Z``, ``line`` (keV or None) and ``identity`` (str)."""
    out = []
    for c, z in blind_peak_search(e, **search_kw):
        L = match_th228(c, library)
        out.append(dict(centre=c, Z=z, line=L, identity=library[L] if L else "unassigned"))
    return out


def print_peak_table(name, e, table):
    n_match = sum(r["line"] is not None for r in table)
    print(f"{name} ({len(e)} events): {len(table)} blind peaks with Z > 5, {n_match} match a 228Th-chain line")
    for r in table:
        tail = f"{r['line']:7.1f} keV  {r['identity']}" if r["line"] else "unassigned"
        print(f"   {r['centre']:7.1f} keV  Z = {r['Z']:6.1f}  ->  {tail}")


# --------------------------------------------------------------------------- line fit
def _nm_fit(nll, starts):
    """Nelder-Mead from several starting points; returns the best ``(x, fun)``."""
    best = None
    for x0 in starts:
        r = minimize(nll, x0, method="Nelder-Mead",
                     options=dict(maxiter=40000, maxfev=40000, xatol=1e-8, fatol=1e-10))
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def resolution_sigma(E0):
    """Generic HPGe resolution model sigma(E) in keV (used only to shape the line template)."""
    return np.sqrt(max(0.11 + 2.5e-4 * E0 + 1.2e-6 * E0 ** 2, 0.05))


def line_test(e, E0, free_mu=False, want_err=False):
    """Gaussian line (generic resolution) + linear background at E0, binned Poisson ML.

    A barrier keeps the expected count positive in every bin; several starts guard
    against local minima. ``free_mu=True`` profiles the peak position over E0 +- 3 keV.

    Returns ``(yield, signed Z, fitted mu, yield error)``; the error (profile likelihood,
    2 dNLL = 1) is computed only if ``want_err``. Z = sign(Y) sqrt(2 [NLL(Y=0) - NLL])."""
    s = resolution_sigma(E0)
    half = max(12, 8 * s)
    bw = 0.5
    ed = np.arange(E0 - half, E0 + half + 1e-9, bw)
    n = np.histogram(e, ed)[0].astype(float)
    c = 0.5 * (ed[1:] + ed[:-1])
    x = (c - E0) / half

    def make_nll(mu_, Y=None):
        g = np.diff(ndtr((ed - mu_) / s))

        def nll(p):
            Y_, b0, b1 = (p[0], p[1], p[2]) if Y is None else (Y, p[0], p[1])
            m = Y_ * g + (b0 + b1 * x) * bw
            return 1e300 if np.any(m <= 0) else np.sum(m - n * np.log(m))
        return nll

    b_start = [n.mean() / bw + 0.05, 0.0]
    Y0 = max(n.sum() - np.median(n) * len(n), 1.0)
    pb, fb = _nm_fit(make_nll(E0, Y=0.0), [b_start])
    best = None
    for mu_ in (np.arange(E0 - 3, E0 + 3 + 1e-9, 0.1) if free_mu else [E0]):
        p, f = _nm_fit(make_nll(mu_), [[0.0] + list(pb), [Y0] + list(pb), [0.5 * Y0] + b_start])
        if best is None or f < best[1]:
            best = (p, f, mu_)
    p, f, mu_ = best
    z = np.sign(p[0]) * np.sqrt(max(2 * (fb - f), 0))
    err = np.nan
    if want_err:
        prof = lambda Y: 2 * (_nm_fit(make_nll(mu_, Y=Y), [list(p[1:]), b_start])[1] - f) - 1.0
        d = np.sqrt(max(n.sum(), 4.0)) * 0.5
        lim = []
        for sgn in (-1, 1):
            k = 1
            while prof(p[0] + sgn * k * d) < 0 and k < 64:
                k *= 2
            lim.append(brentq(prof, p[0], p[0] + sgn * k * d, xtol=1e-3))
        err = 0.5 * (lim[1] - lim[0])
    return p[0], z, mu_, err


# --------------------------------------------------------------------------- tests
def alternative_source_scan(samples, sources=ALT_SOURCES, verbose=True):
    """Signed Z of every alternative-source line in every sample.

    Returns ``{(source, line_keV): {sample: Z}}``."""
    res = {}
    if verbose:
        print(f"{'source':28s} {'line':>8s} " + " ".join(f"{k:>8s}" for k in samples))
    for src, lines in sources.items():
        for L in lines:
            res[(src, L)] = {k: line_test(e, L)[1] for k, e in samples.items()}
            if verbose:
                print(f"{src:28s} {L:8.1f} " + " ".join(f"{res[(src, L)][k]:+8.1f}" for k in samples))
    if verbose:
        zmax = {k: round(max(abs(v[k]) for v in res.values()), 1) for k in samples}
        print(f"\nlargest |Z| among the {len(res)} lines: {zmax}  "
              f"({len(res) * len(samples)} tests: |Z| up to ~2.5 expected from fluctuations)")
    return res


def escape_peak_check(e, zmin=3.0):
    """Library-independent check of the escape-peak identification.

    Fits the 2614.5 FE peak and the SEP / DEP with free positions and returns
    ``dict(FE_minus_SEP, Z_SEP, FE_minus_DEP, Z_DEP)``; a spacing is NaN when its
    peak has Z < zmin. Expected: m_e c^2 = 511.00 and 2 m_e c^2 = 1022.00 keV."""
    fe, sep, dep = (line_test(e, L, free_mu=True) for L in (2614.5, 2103.5, 1592.5))
    return dict(FE_minus_SEP=fe[2] - sep[2] if sep[1] > zmin else np.nan, Z_SEP=sep[1],
                FE_minus_DEP=fe[2] - dep[2] if dep[1] > zmin else np.nan, Z_DEP=dep[1])


def mixture_check(samples, theta_samples, lines=CHECK_LINES, seed=None, target="Target", verbose=True):
    """Test Target = sum_k theta_k * (sample k) line by line.

    For each line, the yield per event y_k in A, B, C is measured with ``line_test``;
    the predicted Target yield is sum_k theta_k y_k, propagated over posterior samples
    ``theta_samples`` (shape (n, 3): theta_A, theta_B, theta_C, pre-cut counts) and the
    y_k errors. Returns ``(rows, chi2_value, p_value)`` with rows
    ``(line, identity, Y_obs, dY_obs, Y_pred, dY_pred, pull)``."""
    theta_samples = np.asarray(theta_samples)[:, :3]
    rng = np.random.default_rng(seed)
    rows = []
    for L in lines:
        yk, sk = np.zeros(3), np.zeros(3)
        for i, k in enumerate("ABC"):
            Y, _, _, dY = line_test(samples[k], L, want_err=True)
            yk[i], sk[i] = Y / len(samples[k]), dY / len(samples[k])
        ys = yk + sk * rng.standard_normal((len(theta_samples), 3))
        pred = np.sum(theta_samples * ys, axis=1)
        Yt, _, _, dYt = line_test(samples[target], L, want_err=True)
        pull = (Yt - pred.mean()) / np.hypot(dYt, pred.std())
        rows.append((L, TH228_LINES.get(L, "?"), Yt, dYt, pred.mean(), pred.std(), pull))
    pulls = np.array([r[-1] for r in rows])
    c2 = float(np.sum(pulls ** 2))
    p = float(chi2.sf(c2, len(pulls)))
    if verbose:
        print(f"{'line (keV)':>10s}  {'decay':26s} {'Target observed':>17s} {'predicted':>16s} {'pull':>6s}")
        for L, nm, Yt, dYt, pm, ps, pu in rows:
            print(f"{L:10.1f}  {nm:26s} {Yt:8.1f} ± {dYt:5.1f}   {pm:7.1f} ± {ps:5.1f}   {pu:+5.2f}")
        print(f"\nchi2 = {c2:.1f} for {len(pulls)} lines (p = {p:.2f}); mean pull = {pulls.mean():+.2f}")
    return rows, c2, p


def qbb_counting_test(e, mu, sigma, roi=(1960.0, 2090.0), sel=None):
    """Counting test for an excess at Q_bb.

    Window mu +- 2 sigma; flat background density from the ROI excluding mu +- 4 sigma.
    Returns ``dict(n_obs, b_exp, excess, p, Z)`` with p = P(N >= n_obs | b)."""
    e = np.asarray(e) if sel is None else np.asarray(e)[sel]
    w_lo, w_hi = mu - 2 * sigma, mu + 2 * sigma
    x_lo, x_hi = mu - 4 * sigma, mu + 4 * sigma
    sb_width = (x_lo - roi[0]) + (roi[1] - x_hi)
    n_w = int(np.sum((e >= w_lo) & (e <= w_hi)))
    n_sb = np.sum((e >= roi[0]) & (e < x_lo)) + np.sum((e > x_hi) & (e <= roi[1]))
    b_w = n_sb / sb_width * (w_hi - w_lo)
    p = float(poisson.sf(n_w - 1, b_w))
    return dict(n_obs=n_w, b_exp=b_w, excess=n_w - b_w, p=p, Z=float(norm.isf(p)) if p < 0.5 else 0.0)


# --------------------------------------------------------------------------- plotting helpers
def seen_from_tables(tables):
    """Map each 228Th line (keV) to a string of sample codes ('A','B','C','T') with a
    blind peak assigned to it. Used to colour the dots of ``plot_decay_chain``."""
    code = {"A": "A", "B": "B", "C": "C", "Target": "T"}
    seen = {L: "" for L in TH228_LINES}
    for k in SAMPLE_ORDER:
        for r in tables.get(k, []):
            if r["line"] is not None and code[k] not in seen[r["line"]]:
                seen[r["line"]] += code[k]
    return seen


def _short_label(L):
    if L is None:
        return "?"
    lab = TH228_LINES[L].split(" (")[0]
    return {"Tl-208 + e+e- annihilation": "511 (e$^+$e$^-$)"}.get(lab, lab) if "DEP" not in lab and "SEP" not in lab else lab[:3]


def plot_labeled_spectra(samples, tables, bin_width=2.0, erange=(100, 2800), axes=None):
    """One log-scale spectrum per sample with every blind peak labelled by its decay
    identity (red '?' = unassigned). Returns the figure."""
    import matplotlib.pyplot as plt
    keys = [k for k in SAMPLE_ORDER if k in samples]
    if axes is None:
        fig, axes = plt.subplots(len(keys), 1, figsize=(12, 2.6 * len(keys)), sharex=True)
    axes = np.atleast_1d(axes)
    eb = np.arange(erange[0], erange[1], bin_width)
    for ax, k in zip(axes, keys):
        h, _ = np.histogram(samples[k], eb)
        ax.stairs(np.where(h > 0, h, np.nan), eb, color=COLORS[k], lw=0.8)
        ax.set_yscale("log")
        ax.set_ylabel(f"counts / {bin_width:g} keV")
        ax.set_title(f"{k} ({len(samples[k])} events)", loc="right", fontsize=10)
        ax.set_ylim(0.7, np.nanmax(np.where(h > 0, h, np.nan)) * 40)   # headroom above the data for labels
        rows_y = (0.70, 0.82, 0.94)                       # label rows in axes fraction, all above the data
        row_last = [-1e9] * len(rows_y)                   # greedy: labels in one row >= 95 keV apart
        for r in tables[k]:
            c = r["centre"]
            j0, j1 = np.searchsorted(eb, c - 8) - 1, np.searchsorted(eb, c + 8)
            yv = max(h[max(j0, 0):min(j1, len(h))].max(), 1)   # anchor on the local maximum
            row = next((i for i, x in enumerate(row_last) if c - x >= 95), len(rows_y) - 1)
            row_last[row] = c
            ax.annotate(f"{_short_label(r['line'])}\n{c:.0f}", (c, yv * 1.15), xytext=(c, rows_y[row]),
                        textcoords=("data", "axes fraction"), ha="center", va="bottom", fontsize=6.5,
                        color=COLORS[k] if r["line"] else "#d00000",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#bbbbbb", shrinkA=0, shrinkB=0))
        ax.axvline(Q_BB, color="#6a4ce2", ls=":", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(Q_BB + 8, 0.45, r"Q$_{\beta\beta}$", color="#6a4ce2", fontsize=8, transform=axes[0].get_xaxis_transform())
    axes[-1].set_xlabel("reconstructed energy (keV)")
    fig = axes[0].figure
    fig.tight_layout()
    return fig


def plot_mixture_pulls(rows, ax=None):
    """Pull of every Target line against the A+B+C mixture prediction."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.6))
    pulls = np.array([r[-1] for r in rows])
    xs = np.arange(len(rows))
    ax.axhspan(-2, 2, color="#f2a600", alpha=0.15, lw=0, label=r"$\pm2\sigma$")
    ax.axhspan(-1, 1, color="#00b894", alpha=0.25, lw=0, label=r"$\pm1\sigma$")
    ax.axhline(0, color="#666666", lw=1)
    ax.errorbar(xs, pulls, yerr=1, fmt="o", color="#191919", ms=6)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r[0]:.0f}" for r in rows])
    ax.set_xlabel("decay line in Target (keV)")
    ax.set_ylabel("(observed − predicted) / σ")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    return ax.figure


# --------------------------------------------------------------------------- decay-chain diagram
#: chain data (half-lives, branchings, gamma intensities) from standard nuclear-data tables
CHAIN_GAMMAS = {  # line keV: (intensity per parent decay, parent)
    241.0: ("4.1%", "Ra-224"), 238.6: ("43.6%", "Pb-212"), 300.1: ("3.2%", "Pb-212"),
    727.3: ("6.7%", "Bi-212"), 785.4: ("1.1%", "Bi-212"), 1620.5: ("1.5%", "Bi-212"),
    2614.5: ("99.8%", "Tl-208"), 583.2: ("85.0%", "Tl-208"), 510.8: ("22.6%", "Tl-208"),
    860.6: ("12.5%", "Tl-208"), 277.4: ("6.6%", "Tl-208"),
}


def plot_decay_chain(seen=None, title=r"The $^{228}$Th decay chain: where each identified energy comes from"):
    """Draw the 228Th decay tree, each gamma line's callout, and how a 2614.5 keV gamma
    makes the FE / SEP / DEP / 511 peaks in the detector.

    ``seen`` maps line energy (keV) -> string of sample codes 'A','B','C','T' with a blind
    peak at that line (see ``seen_from_tables``); filled dots mark those samples.
    Returns the figure (13.33 x 7.5 in, slide format)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

    seen = seen or {}
    sc = lambda L: seen.get(L, "")
    plt.rcParams.update({"mathtext.fontset": "cm"})
    W, H = 13.333, 7.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    K, G = "#222222", "#9a9a9a"
    SCOL = {"A": COLORS["A"], "B": COLORS["B"], "C": COLORS["C"], "T": COLORS["Target"]}

    def nuc(x, y, A, sym, hl, w=0.95, h=0.5, grey=False, hi=False):
        c = G if grey else K
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    lw=1.8 if hi else 1.3, ec=c, fc="#fff6c2" if hi else "white",
                                    ls="--" if grey else "-"))
        ax.text(x, y + 0.07, rf"$^{{{A}}}$" + sym, ha="center", va="center", fontsize=12.5, fontweight="bold", color=c)
        ax.text(x, y - 0.15, hl, ha="center", va="center", fontsize=7.5, color=G if grey else "#555555")

    def arr(p0, p1, lab=None, side="left", grey=False, lw=1.5, off=0.12, fs=10):
        c = G if grey else K
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, lw=lw, color=c,
                                     ls="--" if grey else "-", shrinkA=0, shrinkB=0))
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        if lab:
            ax.text(mx + (-off if side == "left" else off), my, lab, ha="right" if side == "left" else "left",
                    va="center", fontsize=fs, color=c)
        return mx, my

    def gam(x, y, E, I, seen_s, anchor=None, label=None, w=2.15, grey=False):
        c = G if grey else K
        ax.add_patch(FancyBboxPatch((x, y - 0.15), w, 0.3, boxstyle="round,pad=0,rounding_size=0.05",
                                    lw=0.9, ec=c, fc="white"))
        ax.text(x + 0.08, y, label or rf"$\gamma$ {E} keV", ha="left", va="center", fontsize=8.6, color=c,
                fontweight="normal" if grey else "bold")
        ax.text(x + w - 0.82, y, I, ha="right", va="center", fontsize=7.6, color="#666666")
        for j, s in enumerate("ABCT"):
            on = s in seen_s
            ax.add_patch(Circle((x + w - 0.68 + j * 0.17, y), 0.055, fc=SCOL[s] if on else "white",
                                ec=SCOL[s] if on else "#bbbbbb", lw=0.8))
        if anchor is not None:
            ax.plot([anchor[0], x if anchor[0] < x else x + w], [anchor[1], y], color="#aaaaaa", lw=0.7, zorder=0)

    ax.text(0.35, 7.27, title, fontsize=17, fontweight="bold", va="top")

    # ancestors (absent: chain broken at radium)
    Y0 = 6.35
    nuc(0.75, Y0, 232, "Th", r"1.4$\times$10$^{10}$ y", grey=True)
    nuc(1.95, Y0, 228, "Ra", "5.75 y", grey=True)
    nuc(3.15, Y0, 228, "Ac", "6.15 h", grey=True)
    for x0, lab in ((1.23, "α"), (2.43, "β⁻"), (3.63, "β⁻")):
        arr((x0, Y0), (x0 + (0.34 if x0 > 3 else 0.24), Y0), grey=True)
        ax.text(x0 + (0.17 if x0 > 3 else 0.12), Y0 + 0.36, lab, ha="center", fontsize=9, color=G)
    ax.text(0.28, 5.88, r"$^{228}$Ac lines (338, 911, 969 keV) tested:" "\n"
            r"absent in every sample → thorium was" "\n" r"chemically separated: chain starts at $^{228}$Th",
            fontsize=8.3, color="#777777", va="top", linespacing=1.4)

    # main chain
    X = 4.45
    ys = {"Th": 6.35, "Ra": 5.57, "Rn": 4.79, "Po6": 4.01, "Pb2": 3.23, "Bi": 2.45}
    nuc(X, ys["Th"], 228, "Th", "1.91 y", hi=True)
    nuc(X, ys["Ra"], 224, "Ra", "3.63 d")
    nuc(X, ys["Rn"], 220, "Rn", "55.6 s")
    nuc(X, ys["Po6"], 216, "Po", "0.145 s")
    nuc(X, ys["Pb2"], 212, "Pb", "10.64 h")
    nuc(X, ys["Bi"], 212, "Bi", "60.55 min")
    XP, XT, YB = 3.15, 5.75, 1.5
    nuc(XP, YB, 212, "Po", "0.30 µs")
    nuc(XT, YB, 208, "Tl", "3.05 min")
    nuc(X, 0.62, 208, "Pb", "stable", w=1.1, h=0.46)
    h2 = 0.25
    arr((X, ys["Th"] - h2), (X, ys["Ra"] + h2), "α")
    m_rn = arr((X, ys["Ra"] - h2), (X, ys["Rn"] + h2), "α")
    arr((X, ys["Rn"] - h2), (X, ys["Po6"] + h2), "α")
    arr((X, ys["Po6"] - h2), (X, ys["Pb2"] + h2), "α")
    m_pb = arr((X, ys["Pb2"] - h2), (X, ys["Bi"] + h2), "β⁻")
    m_bp = arr((X - 0.3, ys["Bi"] - h2), (XP + 0.2, YB + h2), "β⁻ 64.1%", fs=9)
    m_bt = arr((X + 0.3, ys["Bi"] - h2), (XT - 0.2, YB + h2), "α 35.9%", side="right", fs=9)
    arr((XP + 0.3, YB - h2), (X - 0.4, 0.85), "α", fs=9)
    arr((XT - 0.3, YB - h2), (X + 0.4, 0.85), "β⁻", side="right", fs=9, off=0.1)

    # gamma callouts
    GX = 6.2
    gam(GX, 5.18, "241.0", "4.1%", "", anchor=m_rn, grey=True)
    ax.text(GX + 0.08, 4.88, "not resolved: blends into the 239 keV peak", fontsize=7, color=G, va="center")
    gam(GX, 3.42, "238.6", "43.6%", sc(238.6), anchor=m_pb)
    gam(GX, 3.05, "300.1", "3.2%", sc(300.1), anchor=m_pb)
    gam(GX, 2.45, "1620.5", "1.5%", sc(1620.5), anchor=m_bt)
    gam(0.35, 2.72, "727.3", "6.7%", sc(727.3), anchor=m_bp)
    gam(0.35, 2.35, "785.4", "1.1%", sc(785.4), anchor=m_bp)
    for i, L in enumerate([2614.5, 583.2, 510.8, 860.6, 277.4]):
        gam(GX + 0.35, 1.95 - i * 0.36, f"{L:.1f}", CHAIN_GAMMAS[L][0], sc(L), anchor=(XT + 0.48, YB))

    # legend
    ax.text(0.35, 0.95, "γ intensity = photons per decay of the parent nuclide", fontsize=7.8, color="#555555")
    for j, (s, n) in enumerate([("A", "A"), ("B", "B"), ("C", "C"), ("T", "Target")]):
        ax.add_patch(Circle((0.45 + j * 0.55, 0.67), 0.055, fc=SCOL[s], ec=SCOL[s]))
        ax.text(0.54 + j * 0.55, 0.67, n, fontsize=7.8, va="center")
    ax.text(0.35, 0.48, "filled = blind peak found (Z > 5) in that sample\nhollow = not found", fontsize=7.8,
            color="#555555", va="top", linespacing=1.3)

    # detector panel: what one 2614.5 keV gamma can deposit
    R, RW, RT = 8.95, 4.05, 6.75
    ax.add_patch(FancyBboxPatch((R, 0.2), RW, RT - 0.2, boxstyle="round,pad=0,rounding_size=0.12", lw=1.4, ec=K, fc="white"))
    ax.text(R + RW / 2, RT - 0.17, "Inside the detector", ha="center", va="top", fontsize=11.5, fontweight="bold")
    ax.text(R + RW / 2, RT - 0.47, r"what one 2614.5 keV $\gamma$ from $^{208}$Tl can deposit", ha="center",
            va="top", fontsize=8.8, color="#555555")

    def pbox(x, y, w, h, t, fs=9, bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    lw=1.1, ec=K, fc="white"))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", linespacing=1.3)

    cx = R + RW / 2
    pbox(cx, 5.65, 2.3, 0.42, r"$\gamma$ 2614.5 keV enters", bold=True)
    pbox(R + 1.0, 4.75, 1.65, 0.62, "photo-absorption\n(or full Compton)", fs=8.5)
    pbox(R + 3.0, 4.75, 1.75, 0.62, r"pair production" "\n" r"$\gamma \to e^+e^-$  ($E > 1022$ keV)", fs=8.2)
    arr((cx - 0.4, 5.44), (R + 1.0, 5.06))
    arr((cx + 0.4, 5.44), (R + 3.0, 5.06))
    ax.text(R + 3.0, 4.2, r"$e^+$ annihilates → two 511 keV $\gamma$", ha="center", fontsize=8, color="#555555")
    outs = [("both 511 absorbed", "2614.5 full-energy peak", sc(2614.5)),
            ("one 511 escapes", "SEP = 2614.5 − 511 = 2103.5", sc(2103.5)),
            ("both 511 escape", "DEP = 2614.5 − 1022 = 1592.5", sc(1592.5)),
            ("only a 511 γ absorbed", "511 annihilation peak", sc(510.8))]
    for (a, b, s), y in zip(outs, [3.6, 2.85, 2.1, 1.35]):
        ax.plot([R + 3.0, R + 3.0], [4.44, y + 0.2], color="#cccccc", lw=0.8, zorder=0)
        ax.text(R + 0.25, y + 0.12, a, fontsize=8.4, va="center", color="#444444")
        gam(R + 0.25, y - 0.17, "", "", s, label=b, w=3.55)
    ax.plot([R + 1.0, R + 1.0], [4.44, 3.75], color="#cccccc", lw=0.8, zorder=0)
    ax.text(R + RW / 2, 0.62,
            "DEP: energy deposited in one spot → single-site,\nsignal-like (A's calibration peak)\n"
            "SEP: a 511 γ deposits elsewhere → multi-site,\nbackground-like (B's calibration peak)",
            ha="center", va="center", fontsize=7.6, color="#333333", linespacing=1.45)
    return fig
