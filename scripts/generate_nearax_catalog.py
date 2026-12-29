#!/usr/bin/env python3
"""Generate curated QA, QH, and smooth QI NEARAX catalog and golden parity fixture.

Run once on a host with NEARAX installed (CPU float64):
    CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
      python3 scripts/generate_nearax_catalog.py
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

import nearax as nax
from nearax.plotting import surface_field_strength

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "public/data/nearax-db-v1/catalog.json"
GOLDEN_PATH = ROOT / "tests/fixtures/nearax_qi_qs_golden_v2.json"

NPHI_BOOZER = 48
NTHETA_BOOZER = 48


def compact_vmec_boundary(sol: Any, radius: float, mpol: int = 8, ntor: int = 12) -> dict[str, Any]:
    """Compute uniform-cylindrical VMEC boundary modes and compact to amplitudes > 1e-7."""
    b = nax.vmec_boundary(sol, radius, ntheta=36, mpol=mpol, ntor=ntor, newton_iterations=8)
    if not bool(b.toroidal_angle_converged):
        raise RuntimeError(f"VMEC toroidal angle inversion did not converge at r={radius}")

    rbc = np.asarray(b.RBC, dtype=float)
    rbs = np.asarray(b.RBS, dtype=float)
    zbc = np.asarray(b.ZBC, dtype=float)
    zbs = np.asarray(b.ZBS, dtype=float)
    lasym = bool(sol.lasym)

    modes: list[list[float | int]] = []
    for m in range(mpol + 1):
        for n in range(-ntor, ntor + 1):
            if m == 0 and n < 0:
                continue
            idx = n + ntor
            c_r = float(rbc[idx, m])
            s_z = float(zbs[idx, m])
            s_r = float(rbs[idx, m]) if lasym else 0.0
            c_z = float(zbc[idx, m]) if lasym else 0.0
            if max(abs(c_r), abs(s_z), abs(s_r), abs(c_z)) > 1.0e-7:
                if lasym:
                    modes.append([m, n, round(c_r, 8), round(s_z, 8), round(s_r, 8), round(c_z, 8)])
                else:
                    modes.append([m, n, round(c_r, 8), round(s_z, 8)])

    # Toroidal flux phiedge = spsi * pi * B0 * r^2
    b0_ref = float(sol.inputs.B0)
    spsi = int(sol.inputs.spsi)
    phiedge = spsi * math.pi * b0_ref * (radius ** 2)
    curtor = float(getattr(sol.inputs, "I2", 0.0)) * 2.0 * math.pi * (radius ** 2) / (4.0e-7 * math.pi)
    pressure_axis = -float(getattr(sol.inputs, "p2", 0.0)) * (radius ** 2)

    # Compute exact pointwise Euclidean surface reconstruction error max_{i,j} hypot(dR, dZ)
    R_exact = np.asarray(b.R, dtype=float)
    Z_exact = np.asarray(b.Z, dtype=float)
    n_theta_b, n_phi_b = R_exact.shape
    nfp = int(sol.inputs.axis.nfp)
    theta_g = np.linspace(0.0, 2.0 * math.pi, n_theta_b, endpoint=False)[:, None]
    phi_g = np.linspace(0.0, 2.0 * math.pi / nfp, n_phi_b, endpoint=False)[None, :]
    R_fit = np.zeros_like(R_exact)
    Z_fit = np.zeros_like(Z_exact)
    for row in modes:
        m_i, n_i = int(row[0]), int(row[1])
        ang = m_i * theta_g - n_i * nfp * phi_g
        R_fit += row[2] * np.cos(ang)
        Z_fit += row[3] * np.sin(ang)
        if lasym and len(row) >= 6:
            R_fit += row[4] * np.sin(ang)
            Z_fit += row[5] * np.cos(ang)
    max_pointwise_err = float(np.max(np.hypot(R_exact - R_fit, Z_exact - Z_fit)))

    return {
        "r": round(float(radius), 6),
        "mpol": mpol,
        "ntor": ntor,
        "lasym": lasym,
        "phiedge": float(phiedge),
        "curtor": float(curtor),
        "pressure_axis": float(pressure_axis),
        "raxis_cc": [round(float(v), 8) for v in np.asarray(sol.axis.rc)],
        "zaxis_cs": [round(float(-v), 8) for v in np.asarray(sol.axis.zs)],
        "max_R_error": float(b.maximum_R_reconstruction_error),
        "max_Z_error": float(b.maximum_Z_reconstruction_error),
        "max_reconstruction_error": max_pointwise_err,
        "rel_reconstruction_error": float(max_pointwise_err / max(float(radius), 1.0e-12)),
        "toroidal_angle_converged": bool(b.toroidal_angle_converged),
        "modes": modes,
    }


def sample_boozer_b(sol: Any, radius: float) -> dict[str, Any]:
    """Sample |B|(theta_B, varphi) on a compact 48x48 Boozer grid over one field period."""
    raw = np.asarray(surface_field_strength(sol, radius=radius, ntheta=NTHETA_BOOZER), dtype=float)
    nphi_sol = int(sol.inputs.nphi)
    one_period = raw[:, :nphi_sol]
    varphi = np.asarray(sol.varphi, dtype=float)
    period = 2.0 * math.pi / int(sol.inputs.axis.nfp)
    v_target = np.linspace(0.0, period, NPHI_BOOZER, endpoint=False)

    # Periodic linear interpolation onto uniform varphi grid [0, 2*pi/nfp)
    v_ext = np.concatenate(([varphi[-1] - period], varphi, [varphi[0] + period]))
    grid = np.empty((NTHETA_BOOZER, NPHI_BOOZER), dtype=float)
    for it in range(NTHETA_BOOZER):
        row = one_period[it]
        row_ext = np.concatenate(([row[-1]], row, [row[0]]))
        grid[it] = np.interp(v_target, v_ext, row_ext)

    b_min = float(np.min(grid))
    b_max = float(np.max(grid))
    return {
        "nPhi": NPHI_BOOZER,
        "nTheta": NTHETA_BOOZER,
        "bMin": round(b_min, 6),
        "bMax": round(b_max, 6),
        "values": [round(float(v), 5) for v in grid.ravel()],
    }


def extract_metrics(sol: Any, eval_radius: float) -> dict[str, Any]:
    """Extract 1st/2nd/3rd-order scalar metrics from a NEARAX solution."""
    order = str(sol.order)
    has_r2 = order in ("r2", "r3")
    d2v: float | None = None
    dwell: float | None = None
    dmerc: float | None = None
    r_sing: float | None = None
    b20_var: float | None = None
    l_ggb: float | None = None
    well_status = "n/a (r1)"

    if has_r2:
        d2v = float(sol.d2_volume_d_psi2)
        dwell = float(sol.DWell_times_r2)
        dmerc = float(sol.DMerc_times_r2)
        r_sing = float(sol.r_singularity)
        b20_var = float(sol.B20_variation)
        l_ggb = float(np.min(np.asarray(sol.L_grad_grad_B)))
        well_status = "magnetic well" if d2v < 0.0 else "magnetic hill"

    return {
        "iota": float(sol.iota),
        "iotaN": float(sol.iotaN),
        "helicity": int(sol.helicity),
        "G0": float(sol.G0),
        "axis_length": float(sol.axis_length),
        "min_R0": float(np.min(np.asarray(sol.R0))),
        "max_elongation": float(np.max(np.asarray(sol.elongation))),
        "mean_elongation": float(sol.mean_elongation),
        "min_L_grad_B": float(np.min(np.asarray(sol.L_grad_B))),
        "d2_volume_d_psi2": d2v,
        "magnetic_well_status": well_status,
        "DWell_times_r2": dwell,
        "DMerc_times_r2": dmerc,
        "r_singularity": r_sing,
        "B20_variation": b20_var,
        "L_grad_grad_B": l_ggb,
        "eval_radius": round(float(eval_radius), 6),
    }


def build_catalog() -> list[dict[str, Any]]:
    """Build curated QA, QH, and smooth QI catalog across nfp=1..5 and r1/r2/r3."""
    entries: list[dict[str, Any]] = []

    qs_specs = [
        # --- QA entries ---
        {
            "slug": "r1-section-5-1",
            "name": "r1 Section 5.1 (QA, nfp=3)",
            "family": "QA",
            "paper_preset": "r1 section 5.1",
            "order": "r1",
            "nphi": 71,
            "eval_radius": 0.06,
            "reference": "Landreman, Sengupta & Plunk, J. Plasma Phys. 85, 905850103 (2019), sec. 5.1",
            "summary": "Classic 1st-order 3-period quasiaxisymmetric benchmark with circular cross-section scale.",
        },
        {
            "slug": "r2-section-5-1",
            "name": "r2 Section 5.1 (QA, nfp=2)",
            "family": "QA",
            "paper_preset": "r2 section 5.1",
            "order": "r3",
            "nphi": 71,
            "eval_radius": 0.08,
            "reference": "Landreman & Sengupta, J. Plasma Phys. 85, 815850601 (2019), sec. 5.1",
            "summary": "Two-period vacuum quasiaxisymmetric benchmark solved through 3rd order in radius.",
        },
        {
            "slug": "r2-section-5-2",
            "name": "r2 Section 5.2 (QA, nfp=2)",
            "family": "QA",
            "paper_preset": "r2 section 5.2",
            "order": "r3",
            "nphi": 71,
            "eval_radius": 0.08,
            "reference": "Landreman & Sengupta, J. Plasma Phys. 85, 815850601 (2019), sec. 5.2",
            "summary": "Two-period QA equilibrium with shaping tuned for small B20 variation through r3.",
        },
        {
            "slug": "r2-section-5-3-beta",
            "name": "r2 Section 5.3 (QA finite-beta, nfp=2)",
            "family": "QA",
            "paper_preset": "r2 section 5.3",
            "order": "r2",
            "nphi": 71,
            "eval_radius": 0.05,
            "reference": "Landreman & Sengupta, J. Plasma Phys. 85, 815850601 (2019), sec. 5.3",
            "summary": "Two-period finite-beta QA configuration with plasma current I2 = 0.9 and pressure p2 = -6e5 Pa/m^2.",
        },
        {
            "slug": "precise-qa",
            "name": "Precise QA (nfp=2, r3)",
            "family": "QA",
            "paper_preset": "precise QA",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.08,
            "reference": "Landreman & Paul, Phys. Rev. Lett. 128, 035001 (2022)",
            "summary": "Near-axis representation of the Landreman-Paul precise QA stellarator with low elongation and wide r_singularity.",
        },
        {
            "slug": "precise-qa-well",
            "name": "Precise QA+Well (nfp=2, r3)",
            "family": "QA",
            "paper_preset": "precise QA+well",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.08,
            "reference": "Landreman & Paul, Phys. Rev. Lett. 128, 035001 (2022)",
            "summary": "Two-period precise QA configuration with an intrinsic vacuum magnetic well (d2V/dpsi2 < 0).",
        },
        # --- QH entries ---
        {
            "slug": "r1-section-5-2",
            "name": "r1 Section 5.2 (QH, nfp=4)",
            "family": "QH",
            "paper_preset": "r1 section 5.2",
            "order": "r1",
            "nphi": 71,
            "eval_radius": 0.05,
            "reference": "Landreman, Sengupta & Plunk, J. Plasma Phys. 85, 905850103 (2019), sec. 5.2",
            "summary": "Classic 1st-order 4-period quasihelically symmetric benchmark with strong rotational transform.",
        },
        {
            "slug": "2022-qh-nfp2",
            "name": "2022 QH (nfp=2, r3)",
            "family": "QH",
            "paper_preset": "2022 QH nfp2",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.07,
            "reference": "Landreman, J. Plasma Phys. 88, 905880616 (2022)",
            "summary": "Two-period quasihelically symmetric configuration with strong helical axis excursion.",
        },
        {
            "slug": "2022-qh-nfp3-vacuum",
            "name": "2022 QH Vacuum (nfp=3, r3)",
            "family": "QH",
            "paper_preset": "2022 QH nfp3 vacuum",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.07,
            "reference": "Landreman, J. Plasma Phys. 88, 905880616 (2022)",
            "summary": "Three-period vacuum QH configuration solved through 3rd order with compact B20 variation.",
        },
        {
            "slug": "2022-qh-nfp3-beta",
            "name": "2022 QH Finite-Beta (nfp=3, r3)",
            "family": "QH",
            "paper_preset": "2022 QH nfp3 beta",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.07,
            "reference": "Landreman, J. Plasma Phys. 88, 905880616 (2022)",
            "summary": "Three-period finite-beta QH configuration (p2 = -2e6 Pa/m^2) with a deep magnetic well (d2V/dpsi2 < 0) and negative Mercier stability (DMerc * r^2 = -1.73).",
        },
        {
            "slug": "precise-qh",
            "name": "Precise QH (nfp=4, r3)",
            "family": "QH",
            "paper_preset": "precise QH",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.07,
            "reference": "Landreman & Paul, Phys. Rev. Lett. 128, 035001 (2022)",
            "summary": "Four-period precise quasihelical configuration with high rotational transform and smooth flux surfaces.",
        },
        {
            "slug": "precise-qh-well",
            "name": "Precise QH+Well (nfp=4, r3)",
            "family": "QH",
            "paper_preset": "precise QH+well",
            "order": "r3",
            "nphi": 99,
            "eval_radius": 0.07,
            "reference": "Landreman & Paul, Phys. Rev. Lett. 128, 035001 (2022)",
            "summary": "Near-axis fit of the Landreman-Paul precise QH+well stellarator; on axis the near-axis expansion gives d2V/dpsi2 = +1.88 (slight hill), while the full 3D equilibrium achieves a magnetic well.",
        },
        {
            "slug": "qh-nfp5-r2",
            "name": "5-Period QH Well (nfp=5, r2)",
            "family": "QH",
            "custom_qsc": {
                "nfp": 5,
                "rc": [1.0, 0.5004145, 0.018009815, -0.0021894362],
                "zs": [0.0, -0.51292974, -0.01789916, 0.0014470604],
                "etabar": -1.6550002,
                "B2c": -0.65041685,
                "p2": -92464.91,
                "I2": 0.0,
                "B0": 1.0,
                "order": "r2",
                "nphi": 71,
            },
            "order": "r2",
            "nphi": 71,
            "eval_radius": 0.06,
            "reference": "XGStels #112264 recomputed with NEARAX r2",
            "summary": "Five-period QH configuration with low elongation (2.41), wide r_singularity, and positive Mercier stability.",
        },
    ]

    for spec in qs_specs:
        if "paper_preset" in spec:
            sol = nax.Qsc.from_paper(spec["paper_preset"], order=spec["order"], nphi=spec["nphi"])
        else:
            sol = nax.Qsc(**spec["custom_qsc"])

        r_eval = float(spec["eval_radius"])
        if spec["order"] in ("r2", "r3"):
            r_sing = float(sol.r_singularity)
            r_eval = min(r_eval, 0.45 * r_sing)

        inp = sol.inputs
        entries.append(
            {
                "slug": spec["slug"],
                "name": spec["name"],
                "family": spec["family"],
                "symmetryLabel": (
                    "Quasiaxisymmetric (N = 0)"
                    if spec["family"] == "QA"
                    else f"Quasihelically Symmetric (N = {int(sol.helicity) * int(inp.axis.nfp)})"
                ),
                "mode": "qs",
                "order": str(sol.order),
                "nfp": int(inp.axis.nfp),
                "reference": spec["reference"],
                "summary": spec["summary"],
                "inputs": {
                    "nfp": int(inp.axis.nfp),
                    "rc": [float(x) for x in np.asarray(inp.axis.rc)],
                    "zs": [float(x) for x in np.asarray(inp.axis.zs)],
                    "etabar": float(inp.etabar),
                    "B0": float(inp.B0),
                    "I2": float(inp.I2),
                    "p2": float(inp.p2),
                    "B2c": float(inp.B2c),
                    "B2s": float(inp.B2s),
                    "sigma0": float(inp.sigma0),
                    "order": str(sol.order),
                    "nphi": int(inp.nphi),
                },
                "metrics": extract_metrics(sol, r_eval),
                "vmec_boundary": compact_vmec_boundary(sol, r_eval, mpol=8, ntor=12),
                "boozer_b": sample_boozer_b(sol, r_eval),
            }
        )

    # --- Smooth QI entries across nfp = 1..5 ---
    qi_specs = [
        {
            "slug": "qi-nfp1-jorge-sf",
            "name": "Smooth QI Jorge (nfp=1, simple-fourier)",
            "reference": "Jorge et al., J. Plasma Phys. 88, 175880504 (2022) with Rodriguez et al. (2024) simple-fourier label",
            "summary": "One-period smooth quasi-isodynamic configuration using a 5-mode Fourier field-line label for spectral smoothness.",
            "eval_radius": 0.035,
            "kw": dict(
                nfp=1,
                rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
                zs=[
                    0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0,
                    -0.006980621303449165, 0.0, -0.0006816270917189934, 0.0,
                    -1.4512784317099981e-05, 0.0, -2.839050532138523e-06,
                ],
                B0_vals=[1.0, 0.16915531046156507],
                d_over_curvature=0.5183783762725197,
                d_svals=[0.0, 0.003563114185517955],
                omn_method="simple-fourier",
                k_buffer=5,
                nphi=151,
            ),
        },
        {
            "slug": "qi-nfp1-jorge-nzs",
            "name": "Smooth QI Jorge (nfp=1, non-zone-smoother)",
            "reference": "Camacho Mata et al. (2022) and Jorge et al. (2022), C2-smooth two-power departure",
            "summary": "One-period smooth QI configuration with continuous second derivative at the field maximum.",
            "eval_radius": 0.035,
            "kw": dict(
                nfp=1,
                rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
                zs=[
                    0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0,
                    -0.006980621303449165, 0.0, -0.0006816270917189934, 0.0,
                    -1.4512784317099981e-05, 0.0, -2.839050532138523e-06,
                ],
                B0_vals=[1.0, 0.16915531046156507],
                d_over_curvature=0.5183783762725197,
                d_svals=[0.0, 0.003563114185517955],
                omn_method="non-zone-smoother",
                k_buffer=3,
                p_buffer=4,
                nphi=151,
            ),
        },
        {
            "slug": "qi-nfp1-plh-buffer",
            "name": "QI PLH Benchmark (nfp=1, buffer)",
            "reference": "Plunk, Landreman & Helander, J. Plasma Phys. 85, 905850602 (2019), sec. 8.2",
            "summary": "Classic 1-period quasi-isodynamic benchmark with quartic C2 buffer zones near the field maximum.",
            "eval_radius": 0.04,
            "kw": dict(
                nfp=1,
                rc=[1.0, 0.0, -0.2],
                zs=[0.0, 0.0, 0.35],
                B0_vals=[1.0, 0.1],
                d_over_curvature=0.0,
                d_svals=[0.0, 1.08, 0.26, 0.46],
                omn_method="buffer",
                delta=0.2 * math.pi,
                nphi=151,
            ),
        },
        {
            "slug": "qi-nfp2-smooth",
            "name": "Smooth QI (nfp=2, simple-fourier)",
            "reference": "NEARAX smooth QI construction (nfp=2, simple-fourier k=4)",
            "summary": "Two-period smooth quasi-isodynamic configuration with poloidally closed |B| contours and zero-curvature symmetry points.",
            "eval_radius": 0.035,
            "kw": dict(
                nfp=2,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.14],
                B0_vals=[1.0, 0.14],
                d_over_curvature=0.95,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=99,
            ),
        },
        {
            "slug": "qi-nfp3-smooth",
            "name": "Smooth QI (nfp=3, simple-fourier)",
            "reference": "NEARAX smooth QI construction (nfp=3, simple-fourier k=4)",
            "summary": "Three-period smooth quasi-isodynamic configuration balancing elongation and rotational transform.",
            "eval_radius": 0.03,
            "kw": dict(
                nfp=3,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.08],
                B0_vals=[1.0, 0.12],
                d_over_curvature=1.05,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=99,
            ),
        },
        {
            "slug": "qi-nfp4-smooth",
            "name": "Smooth QI (nfp=4, simple-fourier)",
            "reference": "NEARAX smooth QI construction (nfp=4, simple-fourier k=4)",
            "summary": "Four-period smooth quasi-isodynamic configuration with mirror ratio 1.25 and poloidally closed |B| contours.",
            "eval_radius": 0.025,
            "kw": dict(
                nfp=4,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.05],
                B0_vals=[1.0, 0.11],
                d_over_curvature=1.15,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=99,
            ),
        },
        {
            "slug": "qi-nfp5-smooth",
            "name": "Smooth QI (nfp=5, simple-fourier)",
            "reference": "NEARAX smooth QI construction (nfp=5, simple-fourier k=4)",
            "summary": "Five-period smooth quasi-isodynamic configuration with fivefold toroidal symmetry.",
            "eval_radius": 0.022,
            "kw": dict(
                nfp=5,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.035],
                B0_vals=[1.0, 0.10],
                d_over_curvature=1.20,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=99,
            ),
        },
    ]

    for spec in qi_specs:
        kw = spec["kw"]
        sol = nax.Qic(**kw)
        r_eval = float(spec["eval_radius"])
        inp = sol.inputs
        entries.append(
            {
                "slug": spec["slug"],
                "name": spec["name"],
                "family": "QI",
                "symmetryLabel": f"Quasi-Isodynamic ({inp.omn_method}, H = {int(sol.helicity)})",
                "mode": "qi",
                "order": "r1",
                "nfp": int(inp.axis.nfp),
                "reference": spec["reference"],
                "summary": spec["summary"],
                "inputs": {
                    "nfp": int(inp.axis.nfp),
                    "rc": [float(x) for x in np.asarray(inp.axis.rc)],
                    "zs": [float(x) for x in np.asarray(inp.axis.zs)],
                    "B0_vals": [float(x) for x in np.asarray(inp.B0_vals)],
                    "d_over_curvature": float(np.asarray(inp.d_over_curvature).reshape(-1)[0]),
                    "d_svals": [float(x) for x in np.asarray(inp.d_svals)],
                    "omn_method": str(inp.omn_method),
                    "k_buffer": int(inp.k_buffer),
                    "p_buffer": int(inp.p_buffer),
                    "delta": float(inp.delta),
                    "inflection_modes": [2, 1],
                    "sigma0": float(inp.sigma0),
                    "I2": float(inp.I2),
                    "order": "r1",
                    "nphi": int(inp.nphi),
                },
                "metrics": extract_metrics(sol, r_eval),
                "vmec_boundary": compact_vmec_boundary(sol, r_eval, mpol=6, ntor=14),
                "boozer_b": sample_boozer_b(sol, r_eval),
            }
        )

    return entries


def build_golden_fixture() -> dict[str, Any]:
    """Generate exact NEARAX 1st-order Qsc and Qic golden cases for TypeScript parity tests."""
    qs_cases = []
    for label, preset in [
        ("r1 section 5.1 (QA nfp=3)", "r1 section 5.1"),
        ("r1 section 5.2 (QH nfp=4)", "r1 section 5.2"),
        ("precise QA (nfp=2)", "precise QA"),
        ("precise QH (nfp=4)", "precise QH"),
        ("2022 QH nfp3 vacuum", "2022 QH nfp3 vacuum"),
        ("r2 section 5.3 (QA with I2)", "r2 section 5.3"),
    ]:
        sol = nax.Qsc.from_paper(preset, order="r1", nphi=71)
        inp = sol.inputs
        qs_cases.append(
            {
                "label": label,
                "inputs": {
                    "nfp": int(inp.axis.nfp),
                    "rc": [float(x) for x in np.asarray(inp.axis.rc)],
                    "zs": [float(x) for x in np.asarray(inp.axis.zs)],
                    "etabar": float(inp.etabar),
                    "B0": float(inp.B0),
                    "I2": float(inp.I2),
                    "sigma0": float(inp.sigma0),
                    "nphi": int(inp.nphi),
                },
                "expected": {
                    "iota": float(sol.iota),
                    "iotaN": float(sol.iotaN),
                    "helicity": int(sol.helicity),
                    "axis_length": float(sol.axis_length),
                    "max_elongation": float(np.max(np.asarray(sol.elongation))),
                    "min_L_grad_B": float(np.min(np.asarray(sol.L_grad_B))),
                    "sigma": [float(x) for x in np.asarray(sol.sigma)],
                },
            }
        )

    qi_cases = []
    qi_defs = [
        (
            "QI nfp=1 Jorge simple-fourier",
            dict(
                nfp=1,
                rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
                zs=[
                    0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0,
                    -0.006980621303449165, 0.0, -0.0006816270917189934, 0.0,
                    -1.4512784317099981e-05, 0.0, -2.839050532138523e-06,
                ],
                B0_vals=[1.0, 0.16915531046156507],
                d_over_curvature=0.5183783762725197,
                d_svals=[0.0, 0.003563114185517955],
                omn_method="simple-fourier",
                k_buffer=5,
                nphi=71,
            ),
        ),
        (
            "QI nfp=1 Jorge non-zone-smoother",
            dict(
                nfp=1,
                rc=[1.0, 0.0, -0.4056622889934463, 0.0, 0.07747378220100756, 0.0, -0.007803860877024245],
                zs=[
                    0.0, 0.0, -0.24769666390049602, 0.0, 0.06767352436978152, 0.0,
                    -0.006980621303449165, 0.0, -0.0006816270917189934, 0.0,
                    -1.4512784317099981e-05, 0.0, -2.839050532138523e-06,
                ],
                B0_vals=[1.0, 0.16915531046156507],
                d_over_curvature=0.5183783762725197,
                d_svals=[0.0, 0.003563114185517955],
                omn_method="non-zone-smoother",
                k_buffer=3,
                p_buffer=4,
                nphi=71,
            ),
        ),
        (
            "QI nfp=1 PLH buffer",
            dict(
                nfp=1,
                rc=[1.0, 0.0, -0.2],
                zs=[0.0, 0.0, 0.35],
                B0_vals=[1.0, 0.1],
                d_over_curvature=0.0,
                d_svals=[0.0, 1.08, 0.26, 0.46],
                omn_method="buffer",
                delta=0.2 * math.pi,
                nphi=71,
            ),
        ),
        (
            "QI nfp=2 simple-fourier",
            dict(
                nfp=2,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.14],
                B0_vals=[1.0, 0.14],
                d_over_curvature=0.95,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=71,
            ),
        ),
        (
            "QI nfp=3 non-zone",
            dict(
                nfp=3,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.08],
                B0_vals=[1.0, 0.12],
                d_over_curvature=1.05,
                d_svals=[0.0, 0.0],
                omn_method="non-zone",
                k_buffer=3,
                nphi=71,
            ),
        ),
        (
            "QI nfp=4 simple-fourier",
            dict(
                nfp=4,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.05],
                B0_vals=[1.0, 0.11],
                d_over_curvature=1.15,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=71,
            ),
        ),
        (
            "QI nfp=5 simple-fourier",
            dict(
                nfp=5,
                rc=[1.0, 0.0, 0.0],
                zs=[0.0, 0.0, 0.035],
                B0_vals=[1.0, 0.10],
                d_over_curvature=1.20,
                d_svals=[0.0, 0.0],
                omn_method="simple-fourier",
                k_buffer=4,
                nphi=71,
            ),
        ),
    ]

    for label, kw in qi_defs:
        sol = nax.Qic(**kw)
        inp = sol.inputs
        qi_cases.append(
            {
                "label": label,
                "inputs": {
                    "nfp": int(inp.axis.nfp),
                    "rc": [float(x) for x in np.asarray(inp.axis.rc)],
                    "zs": [float(x) for x in np.asarray(inp.axis.zs)],
                    "B0_vals": [float(x) for x in np.asarray(inp.B0_vals)],
                    "d_over_curvature": float(np.asarray(inp.d_over_curvature).reshape(-1)[0]),
                    "d_svals": [float(x) for x in np.asarray(inp.d_svals)],
                    "omn_method": str(inp.omn_method),
                    "k_buffer": int(inp.k_buffer),
                    "p_buffer": int(inp.p_buffer),
                    "delta": float(inp.delta),
                    "inflection_modes": [2, 1],
                    "sigma0": float(inp.sigma0),
                    "I2": float(inp.I2),
                    "nphi": int(inp.nphi),
                },
                "expected": {
                    "iota": float(sol.iota),
                    "iotaN": float(sol.iotaN),
                    "helicity": int(sol.helicity),
                    "axis_length": float(sol.axis_length),
                    "max_elongation": float(np.max(np.asarray(sol.elongation))),
                    "min_L_grad_B": float(np.min(np.asarray(sol.L_grad_B))),
                    "sigma": [float(x) for x in np.asarray(sol.sigma)],
                },
            }
        )

    return {
        "source": "nearax_cpu_x64",
        "qs_cases": qs_cases,
        "qi_cases": qi_cases,
    }


def main() -> int:
    entries = build_catalog()
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    catalog_payload = {
        "schema_version": 1,
        "pack_id": "nearax-db-v1",
        "license": "CC-BY-4.0",
        "attribution": "Generated with uwplasma/NEARAX (CPU float64). Presets include Landreman/pyQSC BSD-2-Clause cases and published QI benchmarks with full citations.",
        "count": len(entries),
        "entries": entries,
    }
    CATALOG_PATH.write_text(json.dumps(catalog_payload, separators=(",", ":")), encoding="utf-8")

    golden = build_golden_fixture()
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(entries)} entries to {CATALOG_PATH} ({CATALOG_PATH.stat().st_size:,} bytes)")
    print(f"Wrote {len(golden['qs_cases'])} QS + {len(golden['qi_cases'])} QI golden cases to {GOLDEN_PATH}")
    for e in entries:
        m = e["metrics"]
        w = f"{m['d2_volume_d_psi2']:+.2e}" if m["d2_volume_d_psi2"] is not None else "n/a"
        print(
            f"  {e['slug']:22s} {e['family']:2s} {e['order']} nfp={e['nfp']} "
            f"iota={m['iota']:+.5f} elong={m['max_elongation']:5.2f} "
            f"LgradB={m['min_L_grad_B']:.4f} well={w:>9s} "
            f"modes={len(e['vmec_boundary']['modes'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
