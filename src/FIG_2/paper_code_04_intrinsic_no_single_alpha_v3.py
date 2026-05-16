# -*- coding: utf-8 -*-
"""
paper_code_04_intrinsic_no_single_alpha_v3.py

Drop-in replacement for v2 with a numba-JIT-compiled random-walk
inner loop.  All physics, parameters, plotting, and outputs are
identical to v2; only the trajectory simulation is faster.

Numba changes
-------------
- _rw_core_intrinsic is jitted; it takes the precomputed lattice and
  returns final positions, raw p_+ statistics, and an error code.
- The Python wrapper raises ValueError on illegal p_+, preserving
  v2's hard-error semantics.
- abs_dprime_max is now passed in as a scalar argument; lattice
  generation also uses precomputed Phi values to keep the jitted
  code numpy-free.
"""

from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from numba import njit


# ============================================================
# USER PARAMETERS
# ============================================================
OUTNAME = "paper_code_04_intrinsic_no_single_alpha_v3"
FIG_DPI = 180
SEED = 42
SAVE_PNG = True
SAVE_PDF = True
SAVE_DATA = True
SHOW_PLOTS = True

PARAM_MISMATCH_POLICY = "branch"
FRESH_START = False

SIGMA = 2.0
T_MAX = 3.0
N_PARTICLES = 6000
N_REPEATS_HYBRID = 2

ALPHA_0 = 0.25
BETA_DPRIME = 0.50

ALPHA_GRID = np.arange(0.0, 1.0001, 0.05)
SHOW_THEORY = [0.00, 0.25, 0.50, 0.75]

EPS_X = 1e-4
X0 = 0.5

G_A = 0.05
G_B = 1.05

L0 = 0.001

NX_FPE = 600
NBINS_COARSE = 40
NX_FINE = 401
SMOOTH_BANDWIDTH = 0.025

BLIND_FRAC = 0.10

WINDOW_HALF_BINS_V1 = 6
ALPHA_SMOOTH_HALF_BINS_V1 = 4

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

COLOR_HYBRID_PTS = "0.55"
COLOR_HYBRID_LINE = "k"
COLOR_ALPHA_LOC = "#000000"
COLOR_ALPHA_NAIVE = "#D55E00"
COLOR_ALPHA_V1 = "#0072B2"
CMAP_FPE = plt.cm.viridis


# ============================================================
# MODEL DEFINITION
# ============================================================
def f(x):
    return 0.5 - x


def g(x):
    return (x + G_A) * (G_B - x)


def D(x):
    return 0.5 * SIGMA**2 * (g(x) ** 2)


def dD_dx(x):
    gp = (G_B - G_A) - 2.0 * x
    return SIGMA**2 * g(x) * gp


def d2D_dx2(x):
    gp = (G_B - G_A) - 2.0 * x
    return SIGMA**2 * (gp ** 2 - 2.0 * g(x))


_xx_for_dprime = np.linspace(0.0, 1.0, 4001)
ABS_DPRIME_MAX = float(np.max(np.abs(dD_dx(_xx_for_dprime))))
BLIND_THRESHOLD = BLIND_FRAC * ABS_DPRIME_MAX


def Phi_field(x):
    return dD_dx(x) / ABS_DPRIME_MAX


def ell_intrinsic(x, alpha_0=None, beta=None, l0=None):
    if alpha_0 is None: alpha_0 = ALPHA_0
    if beta is None: beta = BETA_DPRIME
    if l0 is None: l0 = L0
    u = D(x) / D(X0)
    return l0 * (u ** alpha_0) * np.exp(beta * Phi_field(x))


def alpha_eff_theory(x, alpha_0=None, beta=None, mask_blind=True):
    if alpha_0 is None: alpha_0 = ALPHA_0
    if beta is None: beta = BETA_DPRIME
    Dx = D(x); Dpx = dD_dx(x); Dppx = d2D_dx2(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = alpha_0 + (beta / ABS_DPRIME_MAX) * (Dx * Dppx / Dpx)
    if mask_blind:
        out = np.where(np.abs(Dpx) < BLIND_THRESHOLD, np.nan, out)
    return out


# ============================================================
# UTILITIES
# ============================================================
def global_l2_loss(x, p_ref, p_cmp):
    return np.trapezoid((p_ref - p_cmp) ** 2, x)


def smoothed_density_on_grid(samples, x_grid, bandwidth):
    dx = x_grid[1] - x_grid[0]
    edges = np.concatenate([[x_grid[0] - 0.5 * dx],
                             0.5 * (x_grid[1:] + x_grid[:-1]),
                             [x_grid[-1] + 0.5 * dx]])
    counts, _ = np.histogram(samples, bins=edges)
    widths = np.diff(edges)
    p_raw = counts / (len(samples) * widths)
    sigma_bins = bandwidth / dx
    radius = max(1, int(np.ceil(4 * sigma_bins)))
    kk = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (kk / sigma_bins) ** 2)
    kernel /= kernel.sum()
    p_pad = np.pad(p_raw, radius, mode="reflect")
    p_smooth = np.convolve(p_pad, kernel, mode="valid")
    p_smooth = np.maximum(p_smooth, 0.0)
    norm = np.trapezoid(p_smooth, x_grid)
    if norm > 0:
        p_smooth /= norm
    return p_smooth


def coarse_histogram(samples, nbins=NBINS_COARSE):
    edges = np.linspace(0.0, 1.0, nbins + 1)
    counts, _ = np.histogram(samples, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    dens = counts / (len(samples) * widths)
    return centers, dens


def generate_intrinsic_lattice(alpha_0=None, beta=None, l0=None):
    if alpha_0 is None: alpha_0 = ALPHA_0
    if beta is None: beta = BETA_DPRIME
    if l0 is None: l0 = L0
    x_list = [EPS_X]
    tau_list = []
    while True:
        x = x_list[-1]
        Dx = D(x)
        ell = ell_intrinsic(x, alpha_0=alpha_0, beta=beta, l0=l0)
        tau = (ell ** 2) / (2.0 * Dx)
        if (x + ell) >= (1.0 - EPS_X):
            break
        tau_list.append(tau)
        x_list.append(x + ell)
    tau_list.append(tau_list[-1] if tau_list else 1e-6)
    return np.array(x_list), np.array(tau_list)


# ============================================================
# NUMBA-JITTED INTRINSIC RW CORE
# ============================================================
@njit(cache=True)
def _rw_core_intrinsic(x_grid, tau_grid, idx0, T_MAX, N_PARTICLES, seed):
    """
    Same shape as _rw_core_drift in paper_code_02 v4: drift case
    with f(x) = 1/2 - x, walking on a precomputed (intrinsic) lattice.
    """
    np.random.seed(seed)
    max_idx = len(x_grid) - 1
    final_x = np.empty(N_PARTICLES, dtype=np.float64)
    p_plus_min = np.inf
    p_plus_max = -np.inf

    for n in range(N_PARTICLES):
        idx = idx0
        t = 0.0
        while True:
            if 0 < idx < max_idx:
                l_right = x_grid[idx + 1] - x_grid[idx]
                l_left = x_grid[idx] - x_grid[idx - 1]
                l_avg = 0.5 * (l_right + l_left)
                tau = tau_grid[idx]
                fx = 0.5 - x_grid[idx]
                p_plus = 0.5 + (fx * tau) / (2.0 * l_avg)
                if p_plus < p_plus_min:
                    p_plus_min = p_plus
                if p_plus > p_plus_max:
                    p_plus_max = p_plus
                if p_plus < 0.0 or p_plus > 1.0:
                    return final_x, p_plus_min, p_plus_max, 1, x_grid[idx]
                if np.random.random() < p_plus:
                    direction = 1
                else:
                    direction = -1
            elif idx <= 0:
                direction = 1
            else:
                direction = -1

            wait = tau_grid[idx]
            if t + wait > T_MAX:
                break
            t += wait
            idx_new = idx + direction
            if idx_new < 0:
                idx_new = 0
            elif idx_new > max_idx:
                idx_new = max_idx
            idx = idx_new
        final_x[n] = x_grid[idx]

    return final_x, p_plus_min, p_plus_max, 0, 0.0


def simulate_intrinsic_rw(seed, alpha_0=None, beta=None,
                          n_particles=None, t_max=None):
    if alpha_0 is None: alpha_0 = ALPHA_0
    if beta is None: beta = BETA_DPRIME
    if n_particles is None: n_particles = N_PARTICLES
    if t_max is None: t_max = T_MAX

    x_grid, tau_grid = generate_intrinsic_lattice(alpha_0=alpha_0, beta=beta)
    idx0 = int(np.argmin(np.abs(x_grid - X0)))

    t0 = time.time()
    final_x, p_min, p_max, err_code, err_x = _rw_core_intrinsic(
        x_grid, tau_grid, idx0, t_max, n_particles, seed
    )
    dt = time.time() - t0
    if err_code != 0:
        raise ValueError(
            f"Illegal p_plus at x = {err_x:.4f}, alpha_0={alpha_0}, beta={beta}, "
            f"sigma={SIGMA}, L0={L0}, G_A={G_A}, G_B={G_B}.  "
            f"Refuse to silently clip."
        )
    rate = n_particles / dt if dt > 0 else float("inf")
    print(f"  Intrinsic RW done (a0={alpha_0}, beta={beta}): "
          f"{n_particles} particles in {dt:.2f} s ({rate:.0f} particles/s)")
    return final_x, p_min, p_max


# ============================================================
# CONSTANT-ALPHA STATIONARY FPE (analytic)
# ============================================================
def stationary_fpe_analytic(alpha, x):
    integrand = f(x) / D(x)
    I = cumulative_trapezoid(integrand, x, initial=0.0)
    log_p = I - (1.0 - alpha) * np.log(D(x))
    log_p -= np.max(log_p)
    p = np.exp(log_p)
    p /= np.trapezoid(p, x)
    return p


def precompute_constant_alpha_fpe_bank(x_target):
    p_bank = []
    for alpha in ALPHA_GRID:
        p_alpha = stationary_fpe_analytic(alpha, x_target)
        p_bank.append(p_alpha)
    return np.array(p_bank)


# ============================================================
# LOCAL-ALPHA DIAGNOSTICS
# ============================================================
def alpha_loc_analytical(x_grid, p_smooth, blind_threshold=None):
    if blind_threshold is None:
        blind_threshold = BLIND_THRESHOLD
    log_p = np.log(np.maximum(p_smooth, 1e-12))
    dlogp_dx = np.gradient(log_p, x_grid, edge_order=2)
    fx = f(x_grid)
    Dx = D(x_grid)
    dDx = dD_dx(x_grid)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = 1.0 - (fx - Dx * dlogp_dx) / dDx
    blind = np.abs(dDx) < blind_threshold
    alpha[blind] = np.nan
    return alpha, blind


def alpha_best_v1_method(x_grid, p_smooth, p_bank,
                         half_window=WINDOW_HALF_BINS_V1,
                         smooth_half=ALPHA_SMOOTH_HALF_BINS_V1):
    n_alpha, n_x = p_bank.shape
    local_loss = np.zeros((n_alpha, n_x), dtype=float)
    dx = x_grid[1] - x_grid[0]
    for i in range(n_x):
        i0 = max(0, i - half_window)
        i1 = min(n_x, i + half_window + 1)
        for a in range(n_alpha):
            diff = p_smooth[i0:i1] - p_bank[a, i0:i1]
            local_loss[a, i] = np.sum(diff * diff) * dx
    alpha_best_raw = ALPHA_GRID[np.argmin(local_loss, axis=0)]
    out = np.empty_like(alpha_best_raw, dtype=float)
    for i in range(n_x):
        i0 = max(0, i - smooth_half)
        i1 = min(n_x, i + smooth_half + 1)
        out[i] = np.mean(alpha_best_raw[i0:i1])
    return out, local_loss


def global_alpha_fit(x_grid, p_smooth, p_bank):
    losses = np.array([global_l2_loss(x_grid, p_smooth, p_bank[k])
                       for k in range(len(ALPHA_GRID))])
    best_idx = int(np.argmin(losses))
    return ALPHA_GRID[best_idx], losses, p_bank[best_idx]


# ============================================================
# PERSISTENT SAMPLE POOL
# ============================================================
PHYSICS_PARAM_KEYS = (
    "SIGMA", "T_MAX",
    "ALPHA_0", "BETA_DPRIME",
    "EPS_X", "X0",
    "G_A", "G_B", "L0",
)


def current_physics_params(alpha_0, beta):
    return {
        "SIGMA": float(SIGMA), "T_MAX": float(T_MAX),
        "ALPHA_0": float(alpha_0), "BETA_DPRIME": float(beta),
        "EPS_X": float(EPS_X), "X0": float(X0),
        "G_A": float(G_A), "G_B": float(G_B), "L0": float(L0),
    }


def params_hash(params):
    import hashlib
    s = ";".join(f"{k}={params[k]:.12g}" for k in sorted(params))
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]


def pool_filename(outdir, alpha_0, beta, suffix=""):
    return outdir / f"{OUTNAME}_pool_a0{alpha_0:g}_b{beta:g}{suffix}.npz"


def _format_param_diff(old, new):
    lines = []
    for k in sorted(set(old) | set(new)):
        ov = old.get(k, "<missing>")
        nv = new.get(k, "<missing>")
        marker = "  " if ov == nv else "* "
        lines.append(f"  {marker}{k:14s}  on-disk={ov!r}  current={nv!r}")
    return "\n".join(lines)


def load_pool(outdir, alpha_0, beta):
    path = pool_filename(outdir, alpha_0, beta)
    cur_params = current_physics_params(alpha_0, beta)
    if FRESH_START:
        print(f"  [pool] FRESH_START is True, ignoring any existing pool at {path.name}")
        return None, 0, [], path
    if not path.exists():
        return None, 0, [], path
    try:
        arc = np.load(path, allow_pickle=True)
    except Exception as e:
        print(f"  [pool] WARNING: could not read existing pool {path.name}: {e}")
        return None, 0, [], path
    stored_params = {k: float(v) for k, v in arc["params"].item().items()}
    if stored_params != cur_params:
        msg = (
            f"\nPool parameter mismatch for {path.name}:\n"
            f"{_format_param_diff(stored_params, cur_params)}\n"
        )
        if PARAM_MISMATCH_POLICY == "error":
            raise RuntimeError(msg)
        elif PARAM_MISMATCH_POLICY == "branch":
            new_path = pool_filename(outdir, alpha_0, beta,
                                     suffix=f"_h{params_hash(cur_params)}")
            print(msg)
            print(f"  [pool] policy=branch: starting a new pool at {new_path.name}")
            if new_path.exists():
                s, nr, nh = load_pool_at_path(new_path, cur_params)
                return s, nr, nh, new_path
            return None, 0, [], new_path
        elif PARAM_MISMATCH_POLICY == "overwrite":
            print(msg)
            return None, 0, [], path
        else:
            raise ValueError(f"Unknown PARAM_MISMATCH_POLICY: {PARAM_MISMATCH_POLICY!r}")
    samples = np.asarray(arc["samples"], dtype=float)
    n_runs = int(arc["n_runs"])
    n_history = list(np.asarray(arc["n_per_run_history"], dtype=int))
    print(f"  [pool] loaded {len(samples)} samples from {path.name} ({n_runs} prior runs)")
    return samples, n_runs, n_history, path


def load_pool_at_path(path, expected_params):
    arc = np.load(path, allow_pickle=True)
    stored = {k: float(v) for k, v in arc["params"].item().items()}
    if stored != expected_params:
        raise RuntimeError(f"Branched pool {path.name} unexpectedly has mismatched params.")
    samples = np.asarray(arc["samples"], dtype=float)
    n_runs = int(arc["n_runs"])
    n_history = list(np.asarray(arc["n_per_run_history"], dtype=int))
    print(f"  [pool] loaded {len(samples)} samples from {path.name} ({n_runs} prior runs)")
    return samples, n_runs, n_history


def save_pool(path, samples, n_runs, n_history, alpha_0, beta):
    params = current_physics_params(alpha_0, beta)
    np.savez(path,
             samples=np.asarray(samples, dtype=np.float32),
             n_runs=np.array(n_runs),
             n_per_run_history=np.array(n_history, dtype=np.int64),
             params=np.array(params, dtype=object))
    print(f"  [pool] wrote {len(samples)} samples to {path.name} ({n_runs} total runs)")


# ============================================================
# RUN ONE INTRINSIC CONFIGURATION END-TO-END
# ============================================================
def run_one_intrinsic(alpha_0, beta, label, base_seed, outdir):
    print(f"\n=== {label}: alpha_0={alpha_0}, beta={beta} ===")

    pool_samples, n_runs_prior, n_history, pool_path = load_pool(
        outdir, alpha_0, beta
    )
    if pool_samples is None:
        pool_samples = np.empty(0, dtype=float)
        n_history = []

    new_samples_list = []
    p_plus_min_global = +np.inf
    p_plus_max_global = -np.inf
    for rep in range(N_REPEATS_HYBRID):
        run_idx = n_runs_prior + rep
        rng_seed = base_seed + 1000 * run_idx + 7
        samples_rep, p_min_rep, p_max_rep = simulate_intrinsic_rw(
            rng_seed, alpha_0=alpha_0, beta=beta
        )
        new_samples_list.append(samples_rep)
        p_plus_min_global = min(p_plus_min_global, p_min_rep)
        p_plus_max_global = max(p_plus_max_global, p_max_rep)
    new_samples = np.concatenate(new_samples_list)
    n_history = n_history + [len(s) for s in new_samples_list]

    samples = np.concatenate([pool_samples, new_samples])
    n_runs = n_runs_prior + N_REPEATS_HYBRID
    save_pool(pool_path, samples, n_runs, n_history, alpha_0, beta)
    print(f"  [pool] this run added {len(new_samples)} samples; "
          f"cumulative total = {len(samples)} (across {n_runs} repetitions)")
    print(f"  [p_+ legality] this run observed p_+ in "
          f"[{p_plus_min_global:.4f}, {p_plus_max_global:.4f}]")

    x_fine = np.linspace(EPS_X, 1.0 - EPS_X, NX_FINE)
    p_smooth = smoothed_density_on_grid(samples, x_fine, SMOOTH_BANDWIDTH)
    x_coarse, p_coarse = coarse_histogram(samples)
    p_bank = precompute_constant_alpha_fpe_bank(x_fine)

    alpha_loc, blind_mask = alpha_loc_analytical(x_fine, p_smooth)
    alpha_v1, _ = alpha_best_v1_method(x_fine, p_smooth, p_bank)
    alpha_glob, global_losses, p_global_best = global_alpha_fit(
        x_fine, p_smooth, p_bank
    )
    alpha_theory = alpha_eff_theory(x_fine, alpha_0=alpha_0, beta=beta)

    print(f"  best global alpha = {alpha_glob:.4f}")

    return {
        "label": label, "alpha_0": alpha_0, "beta": beta,
        "samples": samples, "n_samples_total": len(samples),
        "n_runs_total": n_runs,
        "n_per_run_history": np.array(n_history, dtype=np.int64),
        "x_fine": x_fine, "p_smooth": p_smooth,
        "x_coarse": x_coarse, "p_coarse": p_coarse,
        "p_bank": p_bank,
        "alpha_loc": alpha_loc, "alpha_v1": alpha_v1,
        "alpha_theory": alpha_theory,
        "alpha_global_best": alpha_glob,
        "global_losses": global_losses,
        "p_global_best": p_global_best,
        "blind_mask": blind_mask,
        "p_plus_observed_min": p_plus_min_global,
        "p_plus_observed_max": p_plus_max_global,
    }


# ============================================================
# PLOTTING
# ============================================================
def make_main_figure(R, suffix=""):
    plt.rcParams.update({"font.size": 10, "font.family": "serif",
                          "axes.unicode_minus": False})

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(6.6, 7.6), dpi=FIG_DPI, sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.1]},
    )

    x_fine = R["x_fine"]
    p_smooth = R["p_smooth"]
    x_coarse = R["x_coarse"]
    p_coarse = R["p_coarse"]
    p_bank = R["p_bank"]

    ax0.scatter(x_coarse, p_coarse, s=18, color=COLOR_HYBRID_PTS,
                alpha=0.75, edgecolors="none",
                label="Intrinsic RW (histogram)", zorder=2)
    ax0.plot(x_fine, p_smooth, color=COLOR_HYBRID_LINE, lw=2.0,
             label="Intrinsic density (smoothed)", zorder=3)

    cs = CMAP_FPE(np.linspace(0.15, 0.85, len(SHOW_THEORY)))
    for c, alpha in zip(cs, SHOW_THEORY):
        idx = int(np.argmin(np.abs(ALPHA_GRID - alpha)))
        ax0.plot(x_fine, p_bank[idx], lw=1.6, color=c, alpha=0.9,
                 label=rf"FPE ($\alpha={ALPHA_GRID[idx]:g}$)")

    ax0.plot(x_fine, R["p_global_best"], color="tab:red", ls="--", lw=1.5,
             label=rf"Best global $\alpha={R['alpha_global_best']:.3f}$")

    ax0.set_ylabel(r"Probability density $p(x,t)$")
    ax0.grid(True, linestyle=":", alpha=0.4)
    # legend OUTSIDE axes (top): avoids covering density peaks
    ax0.legend(ncol=3, fontsize=8.4, frameon=True, loc="lower center",
               bbox_to_anchor=(0.5, 1.02))

    ax1.plot(x_fine, R["alpha_theory"], color=COLOR_ALPHA_NAIVE, lw=2.4,
             ls="--",
             label=r"$\alpha_{\mathrm{eff}}^{\mathrm{theory}}(x)=d\ln\ell/d\ln D$")
    ax1.plot(x_fine, R["alpha_v1"], color=COLOR_ALPHA_V1, lw=1.3,
             alpha=0.85,
             label=r"$\alpha_{\mathrm{best}}(x)$ (v1, FPE-fit)")
    ax1.plot(x_fine, R["alpha_loc"], color=COLOR_ALPHA_LOC, lw=2.2,
             label=r"$\alpha_{\mathrm{loc}}(x)$ (from density, $J=0$)")

    if np.any(R["blind_mask"]):
        in_blind = R["blind_mask"].astype(int)
        diffs = np.diff(np.concatenate([[0], in_blind, [0]]))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for s, e in zip(starts, ends):
            ax1.axvspan(x_fine[s], x_fine[min(e, len(x_fine) - 1)],
                        color="0.85", alpha=0.7, zorder=0)
        ax1.axvspan(np.nan, np.nan, color="0.85", alpha=0.7,
                    label=r"blind zone $|D'(x)|<\epsilon$")

    ax1.set_xlabel(r"Position $x$")
    ax1.set_ylabel(r"Local effective $\alpha$")
    ax1.set_ylim(-1.30, 1.80)
    ax1.set_xlim(-0.01, 1.01)
    ax1.axhline(0.0, color="0.6", lw=0.7, ls=":")
    ax1.axhline(0.5, color="0.6", lw=0.7, ls=":")
    ax1.axhline(1.0, color="0.6", lw=0.7, ls=":")
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(ncol=2, fontsize=8.0, frameon=True,
               loc="upper center", bbox_to_anchor=(0.5, -0.22))

    fig.tight_layout()
    fig.subplots_adjust(top=0.86, bottom=0.18)
    return fig


def make_residual_figure(R, suffix=""):
    plt.rcParams.update({"font.size": 10, "font.family": "serif",
                          "axes.unicode_minus": False})

    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=FIG_DPI)
    ax.plot(ALPHA_GRID, R["global_losses"], marker="o", lw=1.7,
            color="tab:blue")
    ax.axvline(R["alpha_global_best"], color="0.3", ls="--", lw=1.2,
               label=rf"best global $\alpha={R['alpha_global_best']:.3f}$")
    ax.set_xlabel(r"Constant candidate $\alpha$")
    ax.set_ylabel(r"Global $L^2$ loss $L(\alpha)$")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig
    plt.rcParams.update({"font.size": 10, "font.family": "serif",
                          "axes.unicode_minus": False})

    fig, ax = plt.subplots(figsize=(5.6, 3.6), dpi=FIG_DPI)
    ax.plot(ALPHA_GRID, R["global_losses"], marker="o", lw=1.7,
            color="tab:blue")
    ax.axvline(R["alpha_global_best"], color="0.3", ls="--", lw=1.2,
               label=rf"best global $\alpha={R['alpha_global_best']:.3f}$")
    ax.set_xlabel(r"Constant candidate $\alpha$")
    ax.set_ylabel(r"Global $L^2$ loss $L(\alpha)$")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    return fig


# ============================================================
# IO
# ============================================================
def save_outputs(outdir, R, fig_main, fig_residual, suffix=""):
    tag = f"{OUTNAME}{suffix}"
    if SAVE_PNG:
        fig_main.savefig(outdir / f"{tag}_main.png", dpi=300, bbox_inches="tight")
        fig_residual.savefig(outdir / f"{tag}_residual.png", dpi=300, bbox_inches="tight")
    if SAVE_PDF:
        fig_main.savefig(outdir / f"{tag}_main.pdf", bbox_inches="tight")
        fig_residual.savefig(outdir / f"{tag}_residual.pdf", bbox_inches="tight")
    if SAVE_DATA:
        archive = {
            "x_fine": R["x_fine"], "p_smooth": R["p_smooth"],
            "x_coarse": R["x_coarse"], "p_coarse": R["p_coarse"],
            "alpha_grid": ALPHA_GRID, "p_bank": R["p_bank"],
            "alpha_loc": R["alpha_loc"], "alpha_v1": R["alpha_v1"],
            "alpha_theory": R["alpha_theory"],
            "alpha_global_best": np.array([R["alpha_global_best"]]),
            "global_losses": R["global_losses"],
            "p_global_best": R["p_global_best"],
            "blind_mask": R["blind_mask"],
            "alpha_0": np.array([R["alpha_0"]]),
            "beta": np.array([R["beta"]]),
            "abs_dprime_max": np.array([ABS_DPRIME_MAX]),
            "blind_threshold": np.array([BLIND_THRESHOLD]),
            "n_samples_total": np.array([R["n_samples_total"]]),
            "n_runs_total": np.array([R["n_runs_total"]]),
            "n_per_run_history": R["n_per_run_history"],
            "p_plus_observed_range": np.array(
                [R["p_plus_observed_min"], R["p_plus_observed_max"]]
            ),
        }
        np.savez(outdir / f"{tag}_data.npz", **archive)


def write_metadata(outdir):
    meta_lines = [
        f"OUTNAME = {OUTNAME}",
        f"SEED = {SEED}", f"SIGMA = {SIGMA}", f"T_MAX = {T_MAX}",
        f"N_PARTICLES = {N_PARTICLES}",
        f"N_REPEATS_HYBRID = {N_REPEATS_HYBRID}",
        f"ALPHA_0 = {ALPHA_0}", f"BETA_DPRIME = {BETA_DPRIME}",
        f"ABS_DPRIME_MAX = {ABS_DPRIME_MAX}",
        f"BLIND_FRAC = {BLIND_FRAC}", f"BLIND_THRESHOLD = {BLIND_THRESHOLD}",
        f"PARAM_MISMATCH_POLICY = {PARAM_MISMATCH_POLICY}",
        f"FRESH_START = {FRESH_START}",
        f"ALPHA_GRID = {ALPHA_GRID.tolist()}",
        f"SHOW_THEORY = {SHOW_THEORY}",
        f"EPS_X = {EPS_X}", f"X0 = {X0}",
        f"L0 = {L0}", f"G_A = {G_A}", f"G_B = {G_B}",
        f"NX_FPE = {NX_FPE}", f"NBINS_COARSE = {NBINS_COARSE}",
        f"NX_FINE = {NX_FINE}", f"SMOOTH_BANDWIDTH = {SMOOTH_BANDWIDTH}",
        f"WINDOW_HALF_BINS_V1 = {WINDOW_HALF_BINS_V1}",
        f"ALPHA_SMOOTH_HALF_BINS_V1 = {ALPHA_SMOOTH_HALF_BINS_V1}",
        "notes = v3: same physics as v2, RW inner loop JIT-compiled with numba.",
    ]
    (outdir / f"{OUTNAME}_metadata.txt").write_text(
        "\n".join(meta_lines), encoding="utf-8"
    )


# ============================================================
# MAIN: forward and mirror in one run
# ============================================================
def main():
    outdir = Path(__file__).resolve().parent
    runs = [
        ("forward",   +BETA_DPRIME, ""),
        ("mirror",    -BETA_DPRIME, "_reverse"),
    ]
    for case_name, beta, suffix in runs:
        R = run_one_intrinsic(
            ALPHA_0, beta,
            label=f"intrinsic D'-asymmetric {case_name} "
                  f"(alpha_0={ALPHA_0}, beta={beta})",
            base_seed=SEED, outdir=outdir,
        )
        fig_main = make_main_figure(R, suffix=suffix)
        fig_resid = make_residual_figure(R, suffix=suffix)
        save_outputs(outdir, R, fig_main, fig_resid, suffix=suffix)
        if not SHOW_PLOTS:
            plt.close(fig_main); plt.close(fig_resid)

    write_metadata(outdir)
    print("\nDone.")
    print(f"Saved outputs with prefixes: {OUTNAME} and {OUTNAME}_reverse")
    print(f"Persistent pools: {OUTNAME}_pool_a0*_b*.npz")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
