# -*- coding: utf-8 -*-
"""
paper_code_02_interpretation_contrast_v4.py

Drop-in replacement for v3 with a numba-JIT-compiled random-walk
inner loop.  All physics, parameters, plotting, and outputs are
identical to v3; only the trajectory simulation is faster.

Numba notes
-----------
- @njit(cache=True) means the first call compiles (~2-3 s) and writes
  to __pycache__/; subsequent runs skip the compile.
- The numba RNG is seeded by np.random.seed() inside the jitted core.
  This is a different stream than np.random.default_rng(), so v3 and
  v4 with the same SEED do NOT produce bit-identical samples; both
  produce statistically equivalent samples.
- To disable numba (e.g. for debugging), run with environment variable
  NUMBA_DISABLE_JIT=1.
- The hard-error semantics are preserved: out-of-bounds p_+ causes
  the jitted core to return a non-zero error code, and the Python
  wrapper raises ValueError with full context.

Expected speedup vs v3: ~30-80x on typical CPUs.
"""

from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import cumulative_trapezoid
from numba import njit


# =========================================================
# 1) USER PARAMETERS
# =========================================================
OUTNAME = "paper_code_02_interpretation_contrast_v4"
SEED = 42

SIGMA = 2.0          # canonical SMM 1983 analog-simulator value
T_MAX = 2.0          # numba-jitted RW lets us go back to the original
                     # T_MAX=2.0 (was reduced to 1.5 in v3 for runtime).
N_PARTICLES = 100000 # also restored to original full count.

ALPHA_LIST = [0.0, 0.5]

# domain and initial condition
EPS_X = 1e-4
X0 = 0.5

# non-uniform lattice
L0 = 0.001
NBINS_HIST = 40

# regularization near boundaries (symmetric: G_B = 1 + G_A)
G_A = 0.05
G_B = 1.05

# grid for analytic stationary curve
NX_FPE = 700

# figure sizing
FIG_SIZE = (3.5, 2.6)
FIG_DPI = 200

COLOR_ITO = "#0072B2"
COLOR_STRATO = "#D55E00"
MARKER_ITO = "o"
MARKER_STRATO = "s"

SAVE_PNG = True
SAVE_PDF = True
SAVE_DATA = True
SAVE_METADATA = True


# =========================================================
# 2) MODEL (Python, used by lattice + analytic FPE)
# =========================================================
def f(x):
    return 0.5 - x


def g(x):
    return (x + G_A) * (G_B - x)


def D(x):
    return 0.5 * SIGMA**2 * (g(x) ** 2)


# =========================================================
# 3) LATTICE
# =========================================================
def generate_lattice(alpha, l0=L0):
    x_list = [EPS_X]
    tau_list = []
    D0 = D(X0)
    while True:
        x = x_list[-1]
        Dx = D(x)
        ell = l0 * (Dx / D0) ** alpha
        tau = (ell ** 2) / (2.0 * Dx)
        if (x + ell) >= (1.0 - EPS_X):
            break
        tau_list.append(tau)
        x_list.append(x + ell)
    tau_list.append(tau_list[-1] if tau_list else 1e-6)
    return np.array(x_list), np.array(tau_list)


# =========================================================
# 4) NUMBA-JITTED RW CORE
# =========================================================
@njit(cache=True)
def _rw_core_drift(x_lattice, tau_lattice, idx0, T_MAX, N_PARTICLES, seed):
    """
    Jitted random-walk core for the drift case f(x) = 1/2 - x.

    Returns
    -------
    final_indices : int64 array of shape (N_PARTICLES,)
    p_plus_min, p_plus_max : float (raw p_+ statistics across all steps)
    error_code : int (0 = OK, 1 = illegal p_+)
    error_x : float (lattice position at which illegality occurred, or 0.0)
    """
    np.random.seed(seed)
    max_idx = len(x_lattice) - 1
    final_indices = np.empty(N_PARTICLES, dtype=np.int64)

    p_plus_min = np.inf
    p_plus_max = -np.inf

    for n in range(N_PARTICLES):
        t = 0.0
        idx = idx0
        while True:
            if 0 < idx < max_idx:
                l_right = x_lattice[idx + 1] - x_lattice[idx]
                l_left = x_lattice[idx] - x_lattice[idx - 1]
                l_avg = 0.5 * (l_right + l_left)
                tau = tau_lattice[idx]
                fx = 0.5 - x_lattice[idx]
                p_plus = 0.5 + (fx * tau) / (2.0 * l_avg)
                if p_plus < p_plus_min:
                    p_plus_min = p_plus
                if p_plus > p_plus_max:
                    p_plus_max = p_plus
                if p_plus < 0.0 or p_plus > 1.0:
                    return final_indices, p_plus_min, p_plus_max, 1, x_lattice[idx]
                if np.random.random() < p_plus:
                    direction = 1
                else:
                    direction = -1
            elif idx <= 0:
                direction = 1
            else:
                direction = -1

            wait = tau_lattice[idx]
            if t + wait > T_MAX:
                break
            t += wait
            idx += direction
        final_indices[n] = idx

    return final_indices, p_plus_min, p_plus_max, 0, 0.0


def simulate_rw(x_lattice, tau_lattice, seed):
    """Python wrapper around the jitted core; raises on error code."""
    idx0 = int(np.argmin(np.abs(x_lattice - X0)))
    t0 = time.time()
    final_idx, p_min, p_max, err_code, err_x = _rw_core_drift(
        x_lattice, tau_lattice, idx0, T_MAX, N_PARTICLES, seed
    )
    dt = time.time() - t0
    if err_code != 0:
        raise ValueError(
            f"Illegal p_plus at x = {err_x:.4f}; "
            f"sigma={SIGMA}, L0={L0}, G_A={G_A}, G_B={G_B}.  "
            f"Refuse to silently clip."
        )
    rate = N_PARTICLES / dt if dt > 0 else float("inf")
    print(f"  RW done: {N_PARTICLES} particles in {dt:.2f} s "
          f"({rate:.0f} particles/s)")
    return final_idx, p_min, p_max


# =========================================================
# 5) ANALYTIC STATIONARY FPE (constant alpha)
# =========================================================
def stationary_fpe_analytic(alpha, x):
    integrand = f(x) / D(x)
    I = cumulative_trapezoid(integrand, x, initial=0.0)
    log_p = I - (1.0 - alpha) * np.log(D(x))
    log_p -= np.max(log_p)
    p = np.exp(log_p)
    p /= np.trapezoid(p, x)
    return p


# =========================================================
# 6) DENSITY ESTIMATION (uniform-x histogram)
# =========================================================
def coarse_grain_density(final_indices, x_lattice, nbins=NBINS_HIST):
    xpos = x_lattice[final_indices]
    edges = np.linspace(0.0, 1.0, nbins + 1)
    counts, _ = np.histogram(xpos, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    dens = counts / (len(final_indices) * widths)
    return centers, dens


# =========================================================
# 7) MAIN
# =========================================================
def main():
    outdir = Path(__file__).resolve().parent

    plt.rcParams.update({
        "font.size": 8.5,
        "font.family": "serif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
    })

    fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=FIG_DPI)

    saved = {}
    p_plus_summary = {}
    colors = {0.0: COLOR_ITO, 0.5: COLOR_STRATO}
    markers = {0.0: MARKER_ITO, 0.5: MARKER_STRATO}

    x_fp_common = np.linspace(EPS_X, 1.0 - EPS_X, NX_FPE)

    for alpha in ALPHA_LIST:
        print(f"\n=== alpha = {alpha} ===")
        x_lattice, tau_lattice = generate_lattice(alpha)
        # use a different seed per alpha so the two distributions are
        # statistically independent
        seed_alpha = SEED + int(round(alpha * 1000))
        final_indices, p_plus_min, p_plus_max = simulate_rw(
            x_lattice, tau_lattice, seed_alpha
        )
        centers, dens = coarse_grain_density(final_indices, x_lattice)

        p_stat = stationary_fpe_analytic(alpha, x_fp_common)

        saved[f"rw_x_alpha_{alpha}"] = centers
        saved[f"rw_p_alpha_{alpha}"] = dens
        saved[f"fpe_stationary_x_alpha_{alpha}"] = x_fp_common
        saved[f"fpe_stationary_p_alpha_{alpha}"] = p_stat
        p_plus_summary[alpha] = (p_plus_min, p_plus_max)

        ax.scatter(centers, dens, s=12, marker=markers[alpha],
                   color=colors[alpha], alpha=0.7, edgecolors="none",
                   zorder=3)
        ax.plot(x_fp_common, p_stat, color=colors[alpha], lw=1.6, zorder=2)

    ax.set_xlabel(r"Position $x$")
    ax.set_ylabel(r"Probability density $p(x,t)$")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, None)
    ax.grid(True, linestyle=":", alpha=0.4, lw=0.6)

    color_handles = [
        Line2D([0], [0], color=COLOR_ITO, lw=1.8,
               marker=MARKER_ITO, markersize=4.5, linestyle="-",
               label="Itô-like, " + r"$\alpha=0$"),
        Line2D([0], [0], color=COLOR_STRATO, lw=1.8,
               marker=MARKER_STRATO, markersize=4.5, linestyle="-",
               label="Stratonovich-like, " + r"$\alpha=1/2$"),
    ]
    style_handles = [
        Line2D([0], [0], color="0.3", lw=0, marker="o", markersize=4.5,
               label="RW (symbols)"),
        Line2D([0], [0], color="0.3", lw=1.6, label="Analytic stationary FPE"),
    ]

    # combined legend OUTSIDE the axes (top), 4 entries in 2 columns
    all_handles = color_handles + style_handles
    ax.legend(handles=all_handles, loc="lower center",
              frameon=True, framealpha=0.9, fontsize=7.2,
              ncol=2, handlelength=2.0, borderpad=0.3,
              columnspacing=1.2,
              bbox_to_anchor=(0.5, 1.02))

    fig.tight_layout(pad=0.3)
    fig.subplots_adjust(top=0.82)

    if SAVE_PNG:
        fig.savefig(outdir / f"{OUTNAME}.png", dpi=400, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(outdir / f"{OUTNAME}.pdf", bbox_inches="tight")
    if SAVE_DATA:
        np.savez(outdir / f"{OUTNAME}.npz", **saved)
    if SAVE_METADATA:
        metadata = {
            "OUTNAME": OUTNAME,
            "SEED": SEED,
            "SIGMA": SIGMA,
            "T_MAX": T_MAX,
            "N_PARTICLES": N_PARTICLES,
            "ALPHA_LIST": ALPHA_LIST,
            "EPS_X": EPS_X,
            "X0": X0,
            "L0": L0,
            "NBINS_HIST": NBINS_HIST,
            "G_A": G_A,
            "G_B": G_B,
            "NX_FPE": NX_FPE,
            "drift": "f(x)=1/2-x",
            "p_plus_observed_range": {
                str(a): list(p_plus_summary[a]) for a in ALPHA_LIST
            },
            "notes": (
                "v4: same physics as v3, but the RW inner loop is JIT-"
                "compiled with numba.  Original T_MAX=2.0 and "
                "N_PARTICLES=100000 restored.  The numba RNG stream "
                "differs from np.random.default_rng, so v3 and v4 give "
                "statistically equivalent (not bit-identical) samples."
            ),
        }
        with open(outdir / f"{OUTNAME}_metadata.txt", "w", encoding="utf-8") as fmeta:
            fmeta.write(json.dumps(metadata, indent=2))

    print()
    print("=== p_+ legality check (raw, un-clipped) ===")
    for a in ALPHA_LIST:
        lo, hi = p_plus_summary[a]
        print(f"  alpha={a}: observed p_+ in [{lo:.4f}, {hi:.4f}]")

    plt.show()


if __name__ == "__main__":
    main()
