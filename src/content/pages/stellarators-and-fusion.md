---
title: "Stellarators and Fusion Physics"
subtitle: "How three-dimensional magnetic fields create rotational transform, suppress particle drifts, and confine fusion plasma."
updated: "2026-12-28"
---

## Why Magnetic Fields Must Twist

In a simple toroidal magnetic field (like a circular solenoid bent into a ring), the field strength is stronger on the inboard side and weaker on the outboard side. Ions and electrons drift vertically in opposite directions because of the magnetic field gradient and curvature. That charge separation creates a vertical electric field that pushes the plasma outward toward the wall.

Twisting the magnetic field lines helically around the torus cancels that vertical drift. A particle moving along a twisted field line spends balanced time on the top and bottom of the torus, so its net radial drift averages close to zero. Physicists measure this twist with the rotational transform `iota`, the number of poloidal turns a field line makes per toroidal transit.

## Two Paths to Rotational Transform

**Tokamaks** keep the external coils simple and axisymmetric, then drive a multi-mega-ampere electric current through the plasma to generate the twisting poloidal field. That strong current introduces free energy for current-driven instabilities and sudden disruptions, and sustaining it continuously requires external current drive.

**Stellarators** generate the rotational transform with three-dimensional external coils and shaped magnetic axes. Because the plasma does not require a large externally driven ohmic current, stellarators avoid major current-driven disruptions and naturally support steady-state operation.

## Quasisymmetry, Quasi-Isodynamicity, and the Near-Axis Expansion

In a general three-dimensional magnetic field, trapped particles can still drift steadily out of the plasma. Two main optimization strategies restore good guiding-center confinement:

- **Quasisymmetry (QS):** The magnetic field strength `|B|` in Boozer coordinates depends on only a single linear combination of angles, `|B| = |B|(theta - N varphi)`.
  - **Quasiaxisymmetry (QA, `N = 0`):** `|B|` is independent of the toroidal Boozer angle `varphi`. QA stellarators mimic tokamak-like neoclassical confinement while still carrying a finite bootstrap current at finite plasma pressure.
  - **Quasihelical Symmetry (QH, `|N| = nfp`):** `|B|` depends only on a helical angle, as demonstrated experimentally on the HSX stellarator at UW-Madison.
- **Quasi-Isodynamicity (QI):** A distinct omnigenity target (not a form of quasisymmetry) in which `|B|` contours close poloidally, minimizing the net bootstrap current as pursued in Wendelstein 7-X.

The **near-axis expansion** (Garren and Boozer, Landreman and Sengupta) solves the MHD equilibrium and quasisymmetry equations asymptotically in the distance `r` from the magnetic axis. Each near-axis evaluation takes milliseconds instead of minutes, making it practical to map hundreds of thousands of candidate designs such as the 245,028 configurations in XGStels.

## Scope and Physical Limits

Near-axis equilibria are exact only close to the magnetic axis. Every 2nd-order configuration carries a finite radius `r_singularity` where the second-order expansion breaks down and nested flux surfaces would self-intersect.

In this portal, interactive 3D flux surfaces, Frenet normal-plane cross-sections, and Boozer `|B|` contours are computed directly in the browser using the exact **1st-order** near-axis equations. For entries from `XGStels.db`, the displayed 2nd-order diagnostics (`r_singularity`, `B20_variation`, `beta`, `DMerc_times_r2`, and `L_grad_grad_B`) are the precomputed values stored in the catalog, and 3D renders of catalog configurations are capped strictly below `0.85 * r_singularity`. To compute full 2nd-order or 3rd-order equilibria and boundary surfaces for custom edits, export the generated `NEARAX` Python script and run it locally in JAX.
