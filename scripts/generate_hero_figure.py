#!/usr/bin/env python3
"""Generate an original hero figure from an XGStels 1st-order near-axis stellarator."""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from matplotlib.collections import PolyCollection
import numpy as np
from PIL import Image


def spectral_diff_matrix(n: int, nfp: int) -> np.ndarray:
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 0.5 * ((-1.0) ** diff) / np.sin(np.pi * diff / n)
    np.fill_diagonal(val, 0.0)
    return val * nfp


def solve_first_order(rc: list[float], zs: list[float], nfp: int, etabar: float, nphi: int = 121):
    phi = np.linspace(0.0, 2.0 * np.pi / nfp, nphi, endpoint=False)
    R0 = np.zeros(nphi)
    Z0 = np.zeros(nphi)
    dR = np.zeros(nphi)
    dZ = np.zeros(nphi)
    d2R = np.zeros(nphi)
    d2Z = np.zeros(nphi)
    d3R = np.zeros(nphi)
    d3Z = np.zeros(nphi)
    for k, rck in enumerate(rc):
        m = k * nfp
        c = np.cos(m * phi)
        s = np.sin(m * phi)
        R0 += rck * c
        dR += -m * rck * s
        d2R += -(m**2) * rck * c
        d3R += (m**3) * rck * s
    for k, zsk in enumerate(zs):
        m = k * nfp
        c = np.cos(m * phi)
        s = np.sin(m * phi)
        Z0 += zsk * s
        dZ += m * zsk * c
        d2Z += -(m**2) * zsk * s
        d3Z += -(m**3) * zsk * c

    r1 = np.stack([dR, R0, dZ], axis=-1)
    r2 = np.stack([d2R - R0, 2.0 * dR, d2Z], axis=-1)
    r3 = np.stack([d3R - 3.0 * dR, 3.0 * d2R - R0, d3Z], axis=-1)

    dl = np.linalg.norm(r1, axis=-1)
    t_cyl = r1 / dl[:, None]
    c12 = np.cross(r1, r2)
    c12_norm = np.linalg.norm(c12, axis=-1)
    kappa = c12_norm / (dl**3)
    tau = np.einsum("ij,ij->i", c12, r3) / (c12_norm**2)

    dot2t = np.einsum("ij,ij->i", r2, t_cyl)
    n_cyl = r2 - dot2t[:, None] * t_cyl
    n_cyl /= np.linalg.norm(n_cyl, axis=-1)[:, None]
    b_cyl = np.cross(t_cyl, n_cyl)

    ang_n = np.arctan2(n_cyl[:, 2], n_cyl[:, 0])
    da = np.diff(np.append(ang_n, ang_n[0]))
    da = (da + np.pi) % (2.0 * np.pi) - np.pi
    helicity = round(float(np.sum(da)) / (2.0 * np.pi)) * nfp

    axis_len = float(np.mean(dl) * 2.0 * np.pi)
    G0 = axis_len / (2.0 * np.pi)
    Dphi = spectral_diff_matrix(nphi, nfp)
    Dvarphi = (axis_len / (2.0 * np.pi * dl))[:, None] * Dphi

    eta2 = etabar**2
    alpha = (eta2**2) / (kappa**4) + 1.0
    rhs_const = -(2.0 * G0 * eta2 / (kappa**2)) * tau

    state = np.zeros(nphi)
    state[0] = float(np.sum(rhs_const) / np.sum(alpha))

    for _ in range(40):
        iotaN = state[0]
        sigma = np.zeros(nphi)
        sigma[1:] = state[1:]
        res = (Dvarphi @ sigma) + iotaN * (alpha + sigma**2) - rhs_const
        if np.max(np.abs(res)) < 1e-12:
            break
        J = Dvarphi.copy()
        J[:, 0] = alpha + sigma**2
        for j in range(1, nphi):
            J[j, j] += 2.0 * iotaN * sigma[j]
        state += np.linalg.solve(J, -res)

    iotaN = float(state[0])
    sigma = np.zeros(nphi)
    sigma[1:] = state[1:]
    iota = iotaN - helicity

    X1c = etabar / kappa
    Y1s = kappa / etabar
    Y1c = kappa * sigma / etabar
    return phi, R0, Z0, n_cyl, b_cyl, X1c, Y1c, Y1s, iota


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    conn = sqlite3.connect(str(root / "app" / "backend" / "XGStels.db"))
    row = conn.execute(
        "SELECT id, nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, iota, r_singularity "
        "FROM XGStels WHERE id = 153665"
    ).fetchone()
    conn.close()

    cfg_id, nfp, rc1, rc2, rc3, zs1, zs2, zs3, etabar, stored_iota, r_sing = row
    rc = [1.0, rc1, rc2, rc3]
    zs = [0.0, zs1, zs2, zs3]
    nphi = 91
    ntheta = 64
    phi, R0, Z0, n_cyl, b_cyl, X1c, Y1c, Y1s, iota = solve_first_order(rc, zs, nfp, etabar, nphi=nphi)
    assert abs(iota - stored_iota) < 1e-6, f"iota mismatch: {iota} vs {stored_iota}"

    r_eval = 0.14  # strictly below 0.85 * r_singularity = 0.1607 m
    n_total = nphi * nfp
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)
    pts = np.zeros((n_total, ntheta, 3))
    B_grid = np.zeros((n_total, ntheta))

    for idx in range(n_total):
        p = idx // nphi
        i = idx % nphi
        ang = phi[i] + 2.0 * np.pi * p / nfp
        cp, sp = math.cos(ang), math.sin(ang)
        ax_x, ax_y, ax_z = R0[i] * cp, R0[i] * sp, Z0[i]
        nx = n_cyl[i, 0] * cp - n_cyl[i, 1] * sp
        ny = n_cyl[i, 0] * sp + n_cyl[i, 1] * cp
        nz = n_cyl[i, 2]
        bx = b_cyl[i, 0] * cp - b_cyl[i, 1] * sp
        by = b_cyl[i, 0] * sp + b_cyl[i, 1] * cp
        bz = b_cyl[i, 2]

        c1 = np.cos(theta)
        s1 = np.sin(theta)
        X = r_eval * X1c[i] * c1
        Y = r_eval * (Y1c[i] * c1 + Y1s[i] * s1)

        pts[idx, :, 0] = ax_x + X * nx + Y * bx
        pts[idx, :, 1] = ax_y + X * ny + Y * by
        pts[idx, :, 2] = ax_z + X * nz + Y * bz
        B_grid[idx, :] = 1.0 + r_eval * etabar * c1

    az = math.radians(22.0)
    el = math.radians(42.0)
    w = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    up_world = np.array([0.0, 0.0, 1.0])
    u = np.cross(up_world, w)
    u /= np.linalg.norm(u)
    v = np.cross(w, u)

    cam_dist = 4.6
    p00 = pts
    p10 = np.roll(pts, -1, axis=0)
    p11 = np.roll(p10, -1, axis=1)
    p01 = np.roll(pts, -1, axis=1)

    b_quad = 0.25 * (
        B_grid
        + np.roll(B_grid, -1, axis=0)
        + np.roll(np.roll(B_grid, -1, axis=0), -1, axis=1)
        + np.roll(B_grid, -1, axis=1)
    )

    quads_3d = np.stack([p00, p10, p11, p01], axis=2).reshape(-1, 4, 3)
    b_flat = b_quad.reshape(-1)

    e1 = quads_3d[:, 1] - quads_3d[:, 0]
    e2 = quads_3d[:, 3] - quads_3d[:, 0]
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(n_len, 1e-12)

    light_dir = np.array([0.45, 0.35, 0.82])
    light_dir /= np.linalg.norm(light_dir)
    light2 = np.array([-0.6, -0.5, 0.4])
    light2 /= np.linalg.norm(light2)
    diff1 = np.abs(normals @ light_dir)
    diff2 = np.abs(normals @ light2)
    shade = np.clip(0.36 + 0.56 * diff1 + 0.18 * diff2, 0.25, 1.08)

    px = quads_3d @ u
    py = quads_3d @ v
    pz = quads_3d @ w
    persp = cam_dist / np.maximum(cam_dist - pz, 0.5)
    sx = px * persp
    sy = py * persp
    depth = np.mean(pz, axis=1)

    order = np.argsort(depth)
    polys_2d = np.stack([sx[order], sy[order]], axis=-1)

    norm = colors.Normalize(vmin=float(B_grid.min()), vmax=float(B_grid.max()))
    cmap = cm.viridis
    rgba = cmap(norm(b_flat[order]))
    rgba[:, :3] = np.clip(rgba[:, :3] * shade[order, None], 0.0, 1.0)

    fig = plt.figure(figsize=(8.0, 5.0), dpi=140, facecolor="#0b1220")
    ax = fig.add_axes([0.02, 0.14, 0.96, 0.84], facecolor="#0b1220")
    coll = PolyCollection(polys_2d, facecolors=rgba, edgecolors=rgba, linewidths=0.25, antialiased=False)
    ax.add_collection(coll)

    xmin, xmax = float(sx.min()), float(sx.max())
    ymin, ymax = float(sy.min()), float(sy.max())
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half_x = max(0.5 * (xmax - xmin) * 1.08, 0.5 * (ymax - ymin) * 1.08 * (8.0 / 4.2))
    half_y = half_x * (4.2 / 8.0)
    ax.set_xlim(cx - half_x, cx + half_x)
    ax.set_ylim(cy - half_y, cy + half_y)
    ax.set_aspect("equal")
    ax.set_axis_off()

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.16, 0.085, 0.68, 0.028])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor("#475569")
    cb.ax.tick_params(colors="#cbd5e1", labelsize=8)
    cb.set_label(
        f"Magnetic field strength |B| (T)  |  XGStels #{cfg_id} (nfp = {nfp}, iota = {stored_iota:.2f})",
        color="#cbd5e1",
        fontsize=8.5,
        labelpad=4,
    )

    out = root / "public" / "images" / "uwplasma-stellarator.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="#0b1220")
    plt.close(fig)

    img = Image.open(out).convert("RGB")
    img.save(out, format="PNG", optimize=True)
    print(f"Saved {out} ({out.stat().st_size:,} bytes), stored_iota={stored_iota:.6f}, solved_iota={iota:.6f}")


if __name__ == "__main__":
    main()
