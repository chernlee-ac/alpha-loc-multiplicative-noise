# -*- coding: utf-8 -*-
"""
paper_code_03_interpretation_contrast_f0_v4.py

Drop-in replacement for v3 with a numba-JIT-compiled random-walk
inner loop.  All physics, parameters, plotting, and outputs are
identical to v3; only the trajectory simulation is faster.

Drift-free f(x) = 0, so p_+ is identically 0.5 and no clipping check
is needed inside the loop.  Reference curves remain the dynamic FPE
at t = T_MAX (NOT analytic stationary), because the finite-time
density is the relevant observable in the drift-free regime.
"""

from pathlib import Path
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from numba import njit


# =========================================================
# 1) USER PARAMETERS
# =========================================================
OUTNAME = "paper_code_03_interpretation_contrast_f0_v4"
SEED = 42

SIGMA = 2.0
T_MAX = 0.2
N_PARTICLES = 1000000

ALPHA_LIST = [0.0, 0.5]

EPS_X = 1e-4
X0 = 0.5
INIT_WIDTH = 0.02

L0 = 0.001
NBINS_HIST = 40

G_A = 0.05
G_B = 1.05

NX_FPE = 700
FPE_METHOD = "BDF"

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
# 2) MODEL
# =========================================================
def f(x):
    return np.zeros_like(x)


def g(x):
    return (x + G_A) * (G_B - x)


def D(x):
    return 0.5 * SIGMA**2 * (g(x) ** 2)


def dD_dx(x):
    gp = (G_B - G_A) - 2.0 * x
    return SIGMA**2 * g(x) * gp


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
# 4) NUMBA-JITTED RW CORE (drift-free: p_+ = 0.5 exactly)
# =========================================================
@njit(cache=True)
def _rw_core_driftfree(x_lattice, tau_lattice, idx0, T_MAX, N_PARTICLES, seed):
    np.random.seed(seed)
    max_idx = len(x_lattice) - 1
    final_indices = np.empty(N_PARTICLES, dtype=np.int64)

    for n in range(N_PARTICLES):
        t = 0.0
        idx = idx0
        while True:
            if idx <= 0:
                direction = 1
            elif idx >= max_idx:
                direction = -1
            else:
                if np.random.random() < 0.5:
                    direction = 1
                else:
                    direction = -1

            wait = tau_lattice[idx]
            if t + wait > T_MAX:
                break
            t += wait
            idx += direction
        final_indices[n] = idx

    return final_indices


def simulate_rw(x_lattice, tau_lattice, seed):
    idx0 = int(np.argmin(np.abs(x_lattice - X0)))
    t0 = time.time()
    final_idx = _rw_core_driftfree(
        x_lattice, tau_lattice, idx0, T_MAX, N_PARTICLES, seed
    )
    dt = time.time() - t0
    rate = N_PARTICLES / dt if dt > 0 else float("inf")
    print(f"  RW done: {N_PARTICLES} particles in {dt:.2f} s "
          f"({rate:.0f} particles/s)")
    return final_idx


# =========================================================
# 5) DYNAMIC FPE (drift removed)
# =========================================================
def solve_fpe_dynamic(alpha, t_limit, Nx=NX_FPE):
    x_fp = np.linspace(EPS_X, 1.0 - EPS_X, Nx)
    p0 = np.exp(-0.5 * ((x_fp - X0) / INIT_WIDTH) ** 2)
    p0 /= np.trapezoid(p0, x_fp)

    def rhs(_t, p):
        Di = D(x_fp)
        dDi = dD_dx(x_fp)
        px = np.gradient(p, x_fp, edge_order=2)
        flux = -(1.0 - alpha) * p * dDi - Di * px
        flux[0] = 0.0
        flux[-1] = 0.0
        return -np.gradient(flux, x_fp, edge_order=2)

    sol = solve_ivp(rhs, (0.0, t_limit), p0, method=FPE_METHOD, t_eval=[t_limit])
    pf = np.maximum(sol.y[:, -1], 0.0)
    pf /= np.trapezoid(pf, x_fp)
    return x_fp, pf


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
    colors = {0.0: COLOR_ITO, 0.5: COLOR_STRATO}
    markers = {0.0: MARKER_ITO, 0.5: MARKER_STRATO}

    for alpha in ALPHA_LIST:
        print(f"\n=== alpha = {alpha} ===")
        x_lattice, tau_lattice = generate_lattice(alpha)
        seed_alpha = SEED + int(round(alpha * 1000))
        final_indices = simulate_rw(x_lattice, tau_lattice, seed_alpha)
        centers, dens = coarse_grain_density(final_indices, x_lattice)
        xf, pf = solve_fpe_dynamic(alpha, T_MAX)

        saved[f"rw_x_alpha_{alpha}"] = centers
        saved[f"rw_p_alpha_{alpha}"] = dens
        saved[f"fpe_x_alpha_{alpha}"] = xf
        saved[f"fpe_p_alpha_{alpha}"] = pf

        ax.scatter(centers, dens, s=12, marker=markers[alpha],
                   color=colors[alpha], alpha=0.7, edgecolors="none",
                   zorder=3)
        ax.plot(xf, pf, color=colors[alpha], lw=1.6, zorder=2)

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
        Line2D([0], [0], color="0.3", lw=1.6,
               label=r"Dynamic FPE @ $t = T_{\max}$"),
    ]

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
            "INIT_WIDTH": INIT_WIDTH,
            "L0": L0,
            "NBINS_HIST": NBINS_HIST,
            "G_A": G_A,
            "G_B": G_B,
            "NX_FPE": NX_FPE,
            "FPE_METHOD": FPE_METHOD,
            "drift": "f(x)=0",
            "notes": (
                "v4: same physics as v3, RW inner loop JIT-compiled with numba."
            ),
        }
        with open(outdir / f"{OUTNAME}_metadata.txt", "w", encoding="utf-8") as fmeta:
            fmeta.write(json.dumps(metadata, indent=2))

    plt.show()


if __name__ == "__main__":
    main()
