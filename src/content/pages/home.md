---
title: "UWPlasma Stellarator Portal"
subtitle: "Interactive stellarator physics, 245,028 quasisymmetric near-axis configurations, and open-source JAX plasma codes from the University of Wisconsin-Madison."
updated: "2026-12-28"
---

Stellarators confine hot fusion plasma with shaped three-dimensional magnetic fields rather than a large toroidal plasma current. Removing the net plasma current eliminates current-driven disruptions and supports steady-state operation.

This portal brings together the research tools developed by the UWPlasma group at UW-Madison in a fast, pure-static web application. Every catalog query, 3D magnetic flux-surface render, and interactive field-line trace runs directly in your browser with zero backend servers.

## What You Can Do Here

- **Explore 245,028 Stellarators (`/catalog`):** Filter the full XGStels near-axis quasisymmetric database across all six field periods (`nfp = 1..6`), inspect signed or absolute rotational transform `iota`, plot Pareto tradeoffs, inspect 3D flux surfaces, and export runnable `NEARAX`, `VMEX`, and `ESSOS` scripts.
- **Build and Trace Live (`/explore`):** Adjust magnetic axis harmonics and near-axis field parameters in real time, watch Boozer `|B|` contours respond, and trace field lines and guiding-center drift orbits into a live Poincare cross-section inside a browser Web Worker.
- **Learn the Physics (`/science`):** Review how magnetic twist confines charged particles, why tokamaks and stellarators differ, and how quasisymmetry suppresses neoclassical particle loss.
- **Browse Open-Source Codes (`/codes`):** Inspect the UWPlasma JAX software stack covering near-axis expansion, 3D MHD equilibria, coil design, particle tracing, turbulence, transport, and liquid-metal blanket MHD.
