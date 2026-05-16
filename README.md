# Microscopic Selection of Stochastic Calculus in Multiplicative-Noise Systems

Simulation code and generated data accompanying the manuscript:

> C. Lee, X. Zhang, H. Ye. \*Microscopic Selection of Stochastic Calculus and the Limitations of Constant-α Descriptions in Multiplicative-Noise Systems\* (2026).

## Overview

This repository provides all code needed to reproduce the numerical results and figures in the manuscript and its Supporting Information (SI). The central objects are:

* A **nonuniform-lattice random-walk simulator** with deterministic reflection at the walls and hard-error enforcement of jump-probability bounds.
* **Analytic and dynamic Fokker–Planck reference solutions** for the constant-α family.
* A **Gaussian-kernel density estimator** with reflective padding.
* The **density-inversion diagnostic** for the local exponent α\_loc(x) (Eq. 4 of the manuscript).

## Repository structure

```
src/
├── FIG\_1/    Manuscript Fig. 1 — symmetric D(x) produces asymmetric
│             stationary densities (gradient-dependent rule, β = ±1/2)
│
├── FIG\_2/    Manuscript Fig. 2 — intrinsic gradient-dependent rule:
│             α\_loc(x) diagnostic and rule-based prediction α\_eff^theory(x)
│             for both β = +1/2 (forward) and β = −1/2 (mirror control)
│
├── FIG\_3/    SI — homogeneous benchmark (Itô α=0 vs Stratonovich α=1/2)
│             with analytic stationary FPE reference
│
├── FIG\_4/    SI — drift-free check (f ≡ 0) with dynamic FPE reference
│
└── FIG\_5/    SI — hybrid microscopic rule (αL=1/2, αR=0, tanh crossover)
              with prescribed mixing weight recovery
```

Each folder contains:

* A self-contained Python script (`.py`) that runs the simulation and generates the figure.
* Pre-computed simulation data (`.npz`) so that figures can be regenerated without re-running the random walks.
* Output figures in `.pdf` and `.png` formats.
* A `\_metadata.txt` file (where present) recording the run parameters and timing.

## Requirements

* Python 3.10+
* NumPy
* SciPy
* Matplotlib
* Numba (optional but recommended; provides \~30–80× speedup for the random-walk inner loop)

Install dependencies:

```
pip install numpy scipy matplotlib numba
```

## Reproducing the figures

Each script is self-contained. From the repository root:

```
python src/FIG\_1/paper\_code\_05\_summary\_symmetry\_v3.py
python src/FIG\_2/paper\_code\_04\_intrinsic\_no\_single\_alpha\_v3.py
python src/FIG\_3/paper\_code\_02\_interpretation\_contrast\_v4.py
python src/FIG\_4/paper\_code\_03\_interpretation\_contrast\_f0\_v4.py
python src/FIG\_5/paper\_code\_03\_hybrid\_no\_single\_alpha\_v7.py
```

Default parameters match the manuscript: σ = 2, ℓ₀ = 10⁻³, a = 0.05, b = 1.05, reflecting walls on \[0, 1]. Trajectory counts and integration times are set in each script header.

To disable Numba JIT compilation (e.g. for debugging):

```
NUMBA\_DISABLE\_JIT=1 python src/FIG\_1/paper\_code\_05\_summary\_symmetry\_v3.py
```

## Parameters

|Parameter|Value|Description|
|-|-|-|
|σ|2|Noise amplitude|
|ℓ₀|10⁻³|Base step length|
|a|0.05|Left offset in g(x) = (x+a)(b−x)|
|b|1.05|Right offset in g(x) = (x+a)(b−x)|
|α₀|1/4|Base exponent for the intrinsic rule|
|β|±1/2|Gradient coupling strength|
|h|0.025|KDE bandwidth|
|N\_x|401|KDE grid points|

## License

[MIT License](LICENSE)

## Contact

Chern Lee — chernlee.ac@gmail.com

