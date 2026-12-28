---
title: "Stellarators and Fusion Physics"
subtitle: "How three-dimensional magnetic fields create rotational transform, suppress particle drifts, and confine fusion plasma."
updated: "2026-12-28"
---

## Why Magnetic Fields Must Twist

In a simple toroidal magnetic field (like a circular solenoid bent into a ring), the field strength is stronger on the inboard side and weaker on the outboard side. Ions and electrons drift vertically in opposite directions because of the magnetic field gradient and curvature. That charge separation creates a vertical electric field that pushes the entire plasma outward to the wall.

Twisting the magnetic field lines helically around the torus cancels that vertical drift. A particle moving along a twisted field line spends equal time on the top and bottom of the torus, so its net radial drift averages close to zero. Physicists measure this twist with the rotational transform `iota`, the number of poloidal turns a field line makes per toroidal transit.

## Two Paths to Rotational Transform

**Tokamaks** keep the external coils simple and axisymmetric, then drive a multi-mega-ampere electric current through the plasma to generate the twisting poloidal field. That strong current introduces a free-energy source for current-driven instabilities and sudden disruptions, and maintaining the current continuously requires external current drive.

**Stellarators** generate the rotational transform with three-dimensional external coils and shaped magnetic axes. Because the plasma does not need a large net toroidal current, stellarators avoid major current-driven disruptions and naturally operate in steady state.

## Quasisymmetry and the Near-Axis Expansion

In an arbitrary three-dimensional magnetic field, trapped particles can still drift steadily out of the plasma. **Quasisymmetry** restores good guiding-center confinement by shaping the 3D field so that the magnetic field strength `|B|` in Boozer coordinates depends on only a single helical combination of angles:

- **Quasiaxisymmetry (QA):** `|B|` is constant along the toroidal Boozer angle (helicity `M = 0`), mimicking tokamak confinement without plasma current.
- **Quasihelical Symmetry (QH):** `|B|` is constant along a helical direction (`M = +- nfp`), as demonstrated experimentally on the HSX stellarator at UW-Madison.
- **Quasi-Isodynamicity (QI):** Field strength contours close poloidally, minimizing bootstrap current as in Wendelstein 7-X.

The **near-axis expansion** (Garren and Boozer, Landreman and Sengupta) solves the MHD equilibrium and quasisymmetry equations asymptotically in the distance `r` from the magnetic axis. A single near-axis evaluation takes milliseconds instead of minutes, making it practical to map hundreds of thousands of candidate designs like the 245,028 configurations in XGStels.

## Scope and Physical Limits

Near-axis equilibria are exact only near the magnetic axis. Every configuration carries a finite radius `r_singularity` where the second-order flux-surface expansion breaks down and nested surfaces would self-intersect. This portal clamps all 3D surface renders strictly below `0.85 * r_singularity` and exports boundary inputs so researchers can refine candidates with full 3D MHD solvers such as `VMEX`.
