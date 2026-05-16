# -*- coding: utf-8 -*-
"""
paper_code_05_summary_symmetry_v3.py

Summary figure: symmetry-forced breakdown of the constant-alpha
description in multiplicative-noise systems.

Same as v2, but reads the numba-accelerated paper_code_04 v3 outputs.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 1) USER PARAMETERS
# =========================================================
OUTNAME = "paper_code_05_summary_symmetry_v3"

DATA_FWD = Path("paper_code_04_intrinsic_no_single_alpha_v3_data.npz")
DATA_REV = Path("paper_code_04_intrinsic_no_single_alpha_v3_reverse_data.npz")

# model parameters (must match paper_code_04 v3)
SIGMA = 2.0
G_A = 0.05
G_B = 1.05

FIG_SIZE = (3.5, 2.4)
FIG_DPI = 200

COLOR_PDENSITY = "#111111"
COLOR_DLANDSCAPE = "0.72"
COLOR_MIDLINE = "0.55"

SAVE_PNG = True
SAVE_PDF = True


# =========================================================
# 2) D(x) FOR OVERLAY
# =========================================================
def g(x):
    return (x + G_A) * (G_B - x)


def D(x):
    return 0.5 * SIGMA**2 * g(x) ** 2


# =========================================================
# 3) MAIN
# =========================================================
def main():
    outdir = Path(__file__).resolve().parent

    fwd_path = outdir / DATA_FWD if not DATA_FWD.is_absolute() else DATA_FWD
    rev_path = outdir / DATA_REV if not DATA_REV.is_absolute() else DATA_REV

    if not fwd_path.exists():
        raise FileNotFoundError(
            f"\nForward-case data file not found: {fwd_path}\n"
            "Run paper_code_04_intrinsic_no_single_alpha_v3.py first; "
            "its main() runs both forward (beta=+0.5) and mirror "
            "(beta=-0.5) in one invocation, producing both files.\n"
        )
    if not rev_path.exists():
        raise FileNotFoundError(
            f"\nMirror-case data file not found: {rev_path}\n"
            "Run paper_code_04_intrinsic_no_single_alpha_v3.py; "
            "its main() automatically produces the reverse data file.\n"
        )

    data_fwd = np.load(fwd_path)
    data_rev = np.load(rev_path)

    beta_fwd = float(data_fwd["beta"][0])
    beta_rev = float(data_rev["beta"][0])
    if beta_fwd <= 0 or beta_rev >= 0:
        print(
            f"Warning: expected beta_fwd > 0 and beta_rev < 0, "
            f"got {beta_fwd} and {beta_rev}."
        )

    x_fwd = data_fwd["x_fine"]
    p_fwd = data_fwd["p_smooth"]
    x_rev = data_rev["x_fine"]
    p_rev = data_rev["p_smooth"]

    x_ref = np.linspace(0, 1, 500)
    Dx = D(x_ref)
    p_peak = max(p_fwd.max(), p_rev.max())
    D_peak_target = 0.40 * p_peak
    D_plot = Dx * (D_peak_target / Dx.max())

    plt.rcParams.update({
        "font.size": 8.5, "font.family": "serif",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    })

    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE, dpi=FIG_DPI,
                              sharey=True, sharex=True)

    panel_specs = [
        (axes[0], x_fwd, p_fwd, beta_fwd, "(a)", "right"),
        (axes[1], x_rev, p_rev, beta_rev, "(b)", "left"),
    ]

    for ax, x_data, p_data, beta_val, panel_label, anno_side in panel_specs:
        ax.fill_between(x_ref, 0, D_plot, color=COLOR_DLANDSCAPE,
                        alpha=0.5, zorder=1, lw=0)
        ax.axvline(0.5, color=COLOR_MIDLINE, lw=0.6, ls=":", zorder=1.5)
        ax.plot(x_data, p_data, color=COLOR_PDENSITY, lw=1.9, zorder=3)

        sign_str = "+" if beta_val > 0 else "\u2212"
        beta_text = f"{panel_label}  $\\beta = {sign_str}1/2$"
        if anno_side == "right":
            ax.text(0.96, 0.94, beta_text, transform=ax.transAxes,
                    fontsize=8.5, fontweight="bold", va="top", ha="right")
        else:
            ax.text(0.04, 0.94, beta_text, transform=ax.transAxes,
                    fontsize=8.5, fontweight="bold", va="top", ha="left")

        ax.set_xlabel(r"Position $x$")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, p_peak * 1.15)
        ax.grid(True, linestyle=":", alpha=0.3, lw=0.5)

    axes[0].set_ylabel(r"Probability density $p(x)$")

    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=COLOR_DLANDSCAPE, alpha=0.5,
              label=r"$D(x)$ symmetric (scaled)"),
        Line2D([0], [0], color=COLOR_PDENSITY, lw=1.9,
               label=r"$p(x)$ simulated"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2,
               frameon=False, fontsize=7.5, handlelength=1.8,
               borderpad=0.2, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(pad=0.3, rect=[0, 0.04, 1, 1])

    if SAVE_PNG:
        fig.savefig(outdir / f"{OUTNAME}.png", dpi=400, bbox_inches="tight")
    if SAVE_PDF:
        fig.savefig(outdir / f"{OUTNAME}.pdf", bbox_inches="tight")

    plt.show()


if __name__ == "__main__":
    main()
