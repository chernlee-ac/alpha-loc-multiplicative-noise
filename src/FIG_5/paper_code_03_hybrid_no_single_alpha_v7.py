# -*- coding: utf-8 -*-
"""
paper_code_03_hybrid_no_single_alpha_v7.py

Changes vs v6 (physics, RW core, pool format unchanged):
  1. ALPHA_GRID extended from [0, 0.5] to [0, 1] so that the global
     L^2 minimum is bracketed for both forward and reverse runs.
     The reverse run in v6 hit the right edge of [0, 0.5] and so
     never identified an interior minimum.
  2. Top panel of the main figure now also plots:
       - the constant-alpha FPE solution at alpha = 0.25, and
       - the global best-fit FPE (red dashed) corresponding to
         alpha_global_best, which is computed but not plotted in v6.
     This matches the description used in the manuscript caption.

All physics, lattice rules, RW inner loop, and saved-pool format
are identical to v6; the persistent .npz pools written by v6 remain
valid and will be reused.
"""

from pathlib import Path
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.integrate import cumulative_trapezoid
from numba import njit


# ============================================================
# USER PARAMETERS
# ============================================================
OUTNAME = "paper_code_03_hybrid_no_single_alpha_v7"
FIG_DPI = 200
SEED = 42
SAVE_PNG = True
SAVE_PDF = True
SAVE_DATA = True
SHOW_PLOTS = True

PARAM_MISMATCH_POLICY = "branch"
FRESH_START = False

SIGMA = 2.0
T_MAX = 3.0
N_PARTICLES = 500000          # numba is fast enough that a single run suffices
N_REPEATS_HYBRID = 2

ALPHA_LEFT = 0.50
ALPHA_RIGHT = 0.00
XC = 0.65
W = 0.05

RUN_REVERSE_CONTROL = False

ALPHA_GRID = np.arange(0.0, 1.0001, 0.025)
SHOW_THEORY = [0.00, 0.25, 0.50]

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

COLOR_DATA_PTS = "0.55"
COLOR_DATA_LINE = "#111111"
COLOR_FPE_ITO = "#0072B2"
COLOR_FPE_STRATO = "#D55E00"
COLOR_ALPHA_LOC = "#111111"
COLOR_ALPHA_NAIVE = "#D55E00"
COLOR_ALPHA_V1 = "#5AA8C7"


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


_xx_for_dprime = np.linspace(0.0, 1.0, 4001)
ABS_DPRIME_MAX = float(np.max(np.abs(dD_dx(_xx_for_dprime))))
BLIND_THRESHOLD = BLIND_FRAC * ABS_DPRIME_MAX


def q_left(x, xc=XC, w=W):
    return 0.5 * (1.0 - np.tanh((x - xc) / w))


def alpha_naive_prediction(x, alpha_L, alpha_R, xc=XC, w=W):
    qL = q_left(x, xc=xc, w=w)
    return qL * alpha_L + (1.0 - qL) * alpha_R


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


# ============================================================
# NUMBA-JITTED HYBRID RW CORE
# ============================================================
@njit(cache=True)
def _rw_core_hybrid(x_left, tau_left, x_right, tau_right,
                    x0, xc, w, T_MAX, N_PARTICLES, seed):
    """
    Returns (final_x, p_plus_min, p_plus_max, error_code, error_x).

    At each step, draws a Bernoulli with probability q_L(x) to decide
    whether to use the left or right lattice; finds the nearest index
    on that lattice; computes p_+ using f(x) = 1/2 - x and the local
    tau / l_avg.
    """
    np.random.seed(seed)
    final_x = np.empty(N_PARTICLES, dtype=np.float64)
    p_plus_min = np.inf
    p_plus_max = -np.inf

    n_left = len(x_left)
    n_right = len(x_right)
    max_idx_left = n_left - 1
    max_idx_right = n_right - 1

    for n in range(N_PARTICLES):
        x = x0
        t = 0.0
        while True:
            qL = 0.5 * (1.0 - np.tanh((x - xc) / w))
            if np.random.random() < qL:
                # use left lattice
                # nearest_index via searchsorted
                k = np.searchsorted(x_left, x)
                if k <= 0:
                    idx = 0
                elif k >= n_left:
                    idx = n_left - 1
                else:
                    if (x - x_left[k - 1]) < (x_left[k] - x):
                        idx = k - 1
                    else:
                        idx = k
                max_idx = max_idx_left
                # local quantities
                if 0 < idx < max_idx:
                    l_right_step = x_left[idx + 1] - x_left[idx]
                    l_left_step = x_left[idx] - x_left[idx - 1]
                    tau = tau_left[idx]
                    x_at_idx = x_left[idx]
                else:
                    tau = tau_left[idx if idx < n_left else n_left - 1]
                    x_at_idx = x_left[idx]
                    l_right_step = 0.0
                    l_left_step = 0.0
                idx_new_max = max_idx_left
                # for advancing position we need x_grid_for_step
                use_left_step = True
            else:
                k = np.searchsorted(x_right, x)
                if k <= 0:
                    idx = 0
                elif k >= n_right:
                    idx = n_right - 1
                else:
                    if (x - x_right[k - 1]) < (x_right[k] - x):
                        idx = k - 1
                    else:
                        idx = k
                max_idx = max_idx_right
                if 0 < idx < max_idx:
                    l_right_step = x_right[idx + 1] - x_right[idx]
                    l_left_step = x_right[idx] - x_right[idx - 1]
                    tau = tau_right[idx]
                    x_at_idx = x_right[idx]
                else:
                    tau = tau_right[idx if idx < n_right else n_right - 1]
                    x_at_idx = x_right[idx]
                    l_right_step = 0.0
                    l_left_step = 0.0
                idx_new_max = max_idx_right
                use_left_step = False

            # decide direction
            if 0 < idx < max_idx:
                l_avg = 0.5 * (l_right_step + l_left_step)
                fx = 0.5 - x_at_idx
                p_plus = 0.5 + (fx * tau) / (2.0 * l_avg)
                if p_plus < p_plus_min:
                    p_plus_min = p_plus
                if p_plus > p_plus_max:
                    p_plus_max = p_plus
                if p_plus < 0.0 or p_plus > 1.0:
                    return final_x, p_plus_min, p_plus_max, 1, x_at_idx
                if np.random.random() < p_plus:
                    direction = 1
                else:
                    direction = -1
            elif idx <= 0:
                direction = 1
            else:
                direction = -1

            wait = tau
            if t + wait > T_MAX:
                break
            t += wait
            idx_new = idx + direction
            if idx_new < 0:
                idx_new = 0
            elif idx_new > idx_new_max:
                idx_new = idx_new_max
            # pull new x from whichever grid we used this step
            if use_left_step:
                x = x_left[idx_new]
            else:
                x = x_right[idx_new]

        final_x[n] = x

    return final_x, p_plus_min, p_plus_max, 0, 0.0


def simulate_hybrid_rw(seed, alpha_L, alpha_R, n_particles=None, t_max=None):
    if n_particles is None:
        n_particles = N_PARTICLES
    if t_max is None:
        t_max = T_MAX
    x_left, tau_left = generate_lattice(alpha_L)
    x_right, tau_right = generate_lattice(alpha_R)

    t0 = time.time()
    final_x, p_min, p_max, err_code, err_x = _rw_core_hybrid(
        x_left, tau_left, x_right, tau_right,
        X0, XC, W, t_max, n_particles, seed
    )
    dt = time.time() - t0

    if err_code != 0:
        raise ValueError(
            f"Illegal p_plus at x = {err_x:.4f} (alpha_L={alpha_L}, "
            f"alpha_R={alpha_R}, sigma={SIGMA}, L0={L0}, "
            f"G_A={G_A}, G_B={G_B}).  Refuse to silently clip."
        )
    rate = n_particles / dt if dt > 0 else float("inf")
    print(f"  Hybrid RW done: {n_particles} particles in {dt:.2f} s "
          f"({rate:.0f} particles/s)")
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
# PERSISTENT POOL (same as v5)
# ============================================================
PHYSICS_PARAM_KEYS = (
    "SIGMA", "T_MAX", "XC", "W",
    "EPS_X", "X0", "G_A", "G_B", "L0",
)


def current_physics_params():
    g = globals()
    return {k: float(g[k]) for k in PHYSICS_PARAM_KEYS}


def params_hash(params):
    import hashlib
    s = ";".join(f"{k}={params[k]:.12g}" for k in sorted(params))
    return hashlib.md5(s.encode("utf-8")).hexdigest()[:8]


def pool_filename(outdir, alpha_L, alpha_R, suffix=""):
    return outdir / f"{OUTNAME}_pool_aL{alpha_L:g}_aR{alpha_R:g}{suffix}.npz"


def _format_param_diff(old, new):
    lines = []
    for k in sorted(set(old) | set(new)):
        ov = old.get(k, "<missing>")
        nv = new.get(k, "<missing>")
        same = (ov == nv)
        marker = "  " if same else "* "
        lines.append(f"  {marker}{k:14s}  on-disk={ov!r}  current={nv!r}")
    return "\n".join(lines)


def load_pool(outdir, alpha_L, alpha_R):
    path = pool_filename(outdir, alpha_L, alpha_R)
    cur_params = current_physics_params()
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
            new_path = pool_filename(outdir, alpha_L, alpha_R,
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
    print(f"  [pool] loaded {len(samples)} samples from {path.name} "
          f"({n_runs} prior runs)")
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


def save_pool(path, samples, n_runs, n_history):
    params = current_physics_params()
    np.savez(path,
             samples=np.asarray(samples, dtype=np.float32),
             n_runs=np.array(n_runs),
             n_per_run_history=np.array(n_history, dtype=np.int64),
             params=np.array(params, dtype=object))
    print(f"  [pool] wrote {len(samples)} samples to {path.name} ({n_runs} total runs)")


# ============================================================
# RUN ONE HYBRID CONFIGURATION END-TO-END
# ============================================================
def run_one_hybrid(alpha_L, alpha_R, label, base_seed, outdir):
    print(f"\n=== {label}: alpha_L={alpha_L}, alpha_R={alpha_R}, xc={XC}, w={W} ===")

    pool_samples, n_runs_prior, n_history, pool_path = load_pool(
        outdir, alpha_L, alpha_R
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
        samples_rep, p_min_rep, p_max_rep = simulate_hybrid_rw(
            rng_seed, alpha_L, alpha_R
        )
        new_samples_list.append(samples_rep)
        p_plus_min_global = min(p_plus_min_global, p_min_rep)
        p_plus_max_global = max(p_plus_max_global, p_max_rep)
    new_samples = np.concatenate(new_samples_list)
    n_history = n_history + [len(s) for s in new_samples_list]

    samples = np.concatenate([pool_samples, new_samples])
    n_runs = n_runs_prior + N_REPEATS_HYBRID
    save_pool(pool_path, samples, n_runs, n_history)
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
    alpha_naive = alpha_naive_prediction(x_fine, alpha_L, alpha_R)

    print(f"  best global alpha = {alpha_glob:.4f}")

    return {
        "label": label, "alpha_L": alpha_L, "alpha_R": alpha_R,
        "samples": samples, "n_samples_total": len(samples),
        "n_runs_total": n_runs,
        "n_per_run_history": np.array(n_history, dtype=np.int64),
        "x_fine": x_fine, "p_smooth": p_smooth,
        "x_coarse": x_coarse, "p_coarse": p_coarse,
        "p_bank": p_bank,
        "alpha_loc": alpha_loc, "alpha_v1": alpha_v1,
        "alpha_naive": alpha_naive,
        "alpha_global_best": alpha_glob,
        "global_losses": global_losses,
        "p_global_best": p_global_best,
        "blind_mask": blind_mask,
        "p_plus_observed_min": p_plus_min_global,
        "p_plus_observed_max": p_plus_max_global,
    }


# ============================================================
# PLOTTING (publication-quality)
# ============================================================
def make_main_figure(R, suffix=""):
    plt.rcParams.update({
        "font.size": 8.5, "font.family": "serif",
        "axes.unicode_minus": False,
        "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 7.2,
    })

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(3.5, 4.6), dpi=FIG_DPI, sharex=True,
        gridspec_kw={"height_ratios": [1.8, 1.0], "hspace": 0.12},
    )

    x_fine = R["x_fine"]
    p_smooth = R["p_smooth"]
    x_coarse = R["x_coarse"]
    p_coarse = R["p_coarse"]
    p_bank = R["p_bank"]

    fpe_styles = [
        (0.0, COLOR_FPE_ITO, r"FPE $\alpha = 0$"),
        (0.25, "#7B5AA6", r"FPE $\alpha = 1/4$"),
        (0.5, COLOR_FPE_STRATO, r"FPE $\alpha = 1/2$"),
    ]
    for alpha_val, col, lbl in fpe_styles:
        idx = int(np.argmin(np.abs(ALPHA_GRID - alpha_val)))
        ax0.plot(x_fine, p_bank[idx], color=col, lw=1.3,
                 alpha=0.85, zorder=2, label=lbl)

    ax0.scatter(x_coarse, p_coarse, s=10, color=COLOR_DATA_PTS,
                alpha=0.75, edgecolors="none", label="Hybrid RW", zorder=3)
    ax0.plot(x_fine, p_smooth, color=COLOR_DATA_LINE, lw=1.8,
             label="Hybrid (smoothed)", zorder=4)

    # global best-fit FPE (red dashed) on top of the data line so it
    # is visible against both the data and the constant-alpha curves
    ax0.plot(x_fine, R["p_global_best"], color="#C81E1E", lw=1.3, ls="--",
             alpha=0.95, zorder=5,
             label=rf"Best global $\alpha={R['alpha_global_best']:.3f}$")

    ax0.set_ylabel(r"Probability density $p(x,t)$")
    ax0.set_ylim(0, None)
    ax0.grid(True, linestyle=":", alpha=0.35, lw=0.5)
    # legend OUTSIDE axes (top): avoids covering density peaks.
    # 6 entries laid out as 3 columns x 2 rows.
    ax0.legend(loc="lower center", frameon=True, framealpha=0.9,
               ncol=3, handlelength=1.6, borderpad=0.3, columnspacing=0.9,
               bbox_to_anchor=(0.5, 1.02))

    if np.any(R["blind_mask"]):
        in_blind = R["blind_mask"].astype(int)
        diffs = np.diff(np.concatenate([[0], in_blind, [0]]))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        for s, e in zip(starts, ends):
            ax1.axvspan(x_fine[s], x_fine[min(e, len(x_fine) - 1)],
                        color="0.87", alpha=0.85, zorder=0, lw=0)

    ax1.plot(x_fine, R["alpha_naive"], color=COLOR_ALPHA_NAIVE, lw=1.6,
             ls="--", zorder=3,
             label=r"Prescribed $q_L\alpha_L + (1-q_L)\alpha_R$")
    ax1.plot(x_fine, R["alpha_v1"], color=COLOR_ALPHA_V1, lw=1.0,
             alpha=0.7, zorder=2,
             label=r"$\alpha_{\mathrm{best}}(x)$ (sliding-window fit)")
    ax1.plot(x_fine, R["alpha_loc"], color=COLOR_ALPHA_LOC, lw=1.8,
             zorder=4, label=r"$\alpha_{\mathrm{loc}}(x)$ (from density)")

    ax1.axhline(0.0, color="0.55", lw=0.6, ls=":")
    ax1.axhline(0.5, color="0.55", lw=0.6, ls=":")
    ax1.set_xlabel(r"Position $x$")
    ax1.set_ylabel(r"Local effective $\alpha$")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.15, 0.75)
    ax1.grid(True, linestyle=":", alpha=0.35, lw=0.5)
    # legend OUTSIDE axes (bottom): avoids covering alpha_loc curve
    ax1.legend(loc="upper center", frameon=True, framealpha=0.9,
               ncol=1, handlelength=2.0, borderpad=0.3,
               bbox_to_anchor=(0.5, -0.22))

    fig.tight_layout(pad=0.4)
    fig.subplots_adjust(top=0.85, bottom=0.21)
    return fig


def make_residual_figure(R, suffix=""):
    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                          "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=FIG_DPI)
    ax.plot(ALPHA_GRID, R["global_losses"], marker="o", lw=1.3,
            markersize=3.5, color=COLOR_FPE_ITO)
    ax.axvline(R["alpha_global_best"], color="0.3", ls="--", lw=1.0,
               label=rf"best global $\alpha={R['alpha_global_best']:.3f}$")
    ax.set_xlabel(r"Constant candidate $\alpha$")
    ax.set_ylabel(r"Global $L^2$ loss $L(\alpha)$")
    ax.grid(True, linestyle=":", alpha=0.35, lw=0.5)
    ax.legend(frameon=True, fontsize=7.5)
    fig.tight_layout(pad=0.3)
    return fig


# ============================================================
# IO
# ============================================================
def save_outputs(outdir, R, fig_main, fig_residual, suffix=""):
    tag = f"{OUTNAME}{suffix}"
    if SAVE_PNG:
        fig_main.savefig(outdir / f"{tag}_main.png", dpi=400, bbox_inches="tight")
        fig_residual.savefig(outdir / f"{tag}_residual.png", dpi=400, bbox_inches="tight")
    if SAVE_PDF:
        fig_main.savefig(outdir / f"{tag}_main.pdf", bbox_inches="tight")
        fig_residual.savefig(outdir / f"{tag}_residual.pdf", bbox_inches="tight")
    if SAVE_DATA:
        archive = {
            "x_fine": R["x_fine"], "p_smooth": R["p_smooth"],
            "x_coarse": R["x_coarse"], "p_coarse": R["p_coarse"],
            "alpha_grid": ALPHA_GRID, "p_bank": R["p_bank"],
            "alpha_loc": R["alpha_loc"], "alpha_v1": R["alpha_v1"],
            "alpha_naive": R["alpha_naive"],
            "alpha_global_best": np.array([R["alpha_global_best"]]),
            "global_losses": R["global_losses"],
            "p_global_best": R["p_global_best"],
            "blind_mask": R["blind_mask"],
            "alpha_L": np.array([R["alpha_L"]]),
            "alpha_R": np.array([R["alpha_R"]]),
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
        f"ALPHA_LEFT = {ALPHA_LEFT}", f"ALPHA_RIGHT = {ALPHA_RIGHT}",
        f"XC = {XC}", f"W = {W}",
        f"RUN_REVERSE_CONTROL = {RUN_REVERSE_CONTROL}",
        f"PARAM_MISMATCH_POLICY = {PARAM_MISMATCH_POLICY}",
        f"FRESH_START = {FRESH_START}",
        f"ALPHA_GRID = {ALPHA_GRID.tolist()}",
        f"SHOW_THEORY = {SHOW_THEORY}",
        f"EPS_X = {EPS_X}", f"X0 = {X0}",
        f"L0 = {L0}", f"G_A = {G_A}", f"G_B = {G_B}",
        f"ABS_DPRIME_MAX = {ABS_DPRIME_MAX}",
        f"BLIND_FRAC = {BLIND_FRAC}", f"BLIND_THRESHOLD = {BLIND_THRESHOLD}",
        f"NX_FPE = {NX_FPE}", f"NBINS_COARSE = {NBINS_COARSE}",
        f"NX_FINE = {NX_FINE}", f"SMOOTH_BANDWIDTH = {SMOOTH_BANDWIDTH}",
        f"WINDOW_HALF_BINS_V1 = {WINDOW_HALF_BINS_V1}",
        f"ALPHA_SMOOTH_HALF_BINS_V1 = {ALPHA_SMOOTH_HALF_BINS_V1}",
        "notes = v6: same physics as v5, RW inner loop JIT-compiled with numba.",
    ]
    (outdir / f"{OUTNAME}_metadata.txt").write_text(
        "\n".join(meta_lines), encoding="utf-8"
    )


# ============================================================
# MAIN
# ============================================================
def main():
    outdir = Path(__file__).resolve().parent

    R_fwd = run_one_hybrid(ALPHA_LEFT, ALPHA_RIGHT,
                            label="forward (alpha_L=1/2 on left)",
                            base_seed=SEED, outdir=outdir)
    fig_main_fwd = make_main_figure(R_fwd, suffix="")
    fig_resid_fwd = make_residual_figure(R_fwd, suffix="")
    save_outputs(outdir, R_fwd, fig_main_fwd, fig_resid_fwd, suffix="")

    if RUN_REVERSE_CONTROL:
        R_rev = run_one_hybrid(ALPHA_RIGHT, ALPHA_LEFT,
                                label="reverse (alpha_L=0 on left)",
                                base_seed=SEED + 7, outdir=outdir)
        fig_main_rev = make_main_figure(R_rev, suffix="_reverse")
        fig_resid_rev = make_residual_figure(R_rev, suffix="_reverse")
        save_outputs(outdir, R_rev, fig_main_rev, fig_resid_rev, suffix="_reverse")

    write_metadata(outdir)
    print("\nDone.")
    print(f"Saved outputs with prefix: {OUTNAME}")
    print(f"Persistent pools: {OUTNAME}_pool_aL*_aR*.npz")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
