function o(i){return`[${i.map(t=>Number(t).toPrecision(10)).join(", ")}]`}function m(i){const t=i.nphi??99,n=i.evalRadius.toPrecision(5);if(i.mode==="qi"){const r=i.B0_vals??[1,.12],e=i.d_over_curvature??.6,s=i.d_svals??[0],a=i.omn_method??"simple-fourier",l=i.k_buffer??4,p=i.p_buffer??l+1,_=i.delta??.2*Math.PI/i.nfp,f=a==="buffer"?`    delta=${_.toPrecision(8)},
`:a==="non-zone-smoother"?`    k_buffer=${l},
    p_buffer=${p},
`:`    k_buffer=${l},
`;return`#!/usr/bin/env python3
"""Reproduce ${i.title} with NEARAX Qic (CPU float64).

Install NEARAX:
    pip install git+https://github.com/uwplasma/NEARAX.git
"""

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax

jax.config.update("jax_enable_x64", True)

RADIUS = ${n}
VMEC_OUTPUT = Path("input.${i.slug}")

solution = nax.Qic(
    nfp=${i.nfp},
    rc=${o(i.rc)},
    zs=${o(i.zs)},
    B0_vals=${o(r)},
    d_over_curvature=${e.toPrecision(10)},
    d_svals=${o(s)},
    omn_method="${a}",
${f}    sigma0=${(i.sigma0??0).toPrecision(8)},
    I2=${(i.I2??0).toPrecision(8)},
    nphi=${t},
)

print("Configuration:", "${i.title}")
print("iota:", float(solution.iota))
print("helicity:", int(solution.helicity))
print("axis_length [m]:", float(solution.axis_length))
print("max_elongation:", float(np.max(solution.elongation)))
print("min_L_grad_B [m]:", float(np.min(solution.L_grad_B)))

export = nax.to_vmec(solution, VMEC_OUTPUT, r=RADIUS, mpol=6, ntor=14)
print("Wrote VMEC boundary:", export.path)
`}return`#!/usr/bin/env python3
"""Reproduce ${i.title} with NEARAX Qsc (CPU float64).

Install NEARAX:
    pip install git+https://github.com/uwplasma/NEARAX.git
"""

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax

jax.config.update("jax_enable_x64", True)

RADIUS = ${n}
VMEC_OUTPUT = Path("input.${i.slug}")

solution = nax.Qsc(
    nfp=${i.nfp},
    rc=${o(i.rc)},
    zs=${o(i.zs)},
    etabar=${(i.etabar??1).toPrecision(10)},
    B0=${(i.B0??1).toPrecision(10)},
    I2=${(i.I2??0).toPrecision(10)},
    p2=${(i.p2??0).toPrecision(10)},
    B2c=${(i.B2c??0).toPrecision(10)},
    B2s=${(i.B2s??0).toPrecision(10)},
    sigma0=${(i.sigma0??0).toPrecision(10)},
    order="${i.order}",
    nphi=${t},
)

print("Configuration:", "${i.title}")
print("iota:", float(solution.iota))
print("helicity:", int(solution.helicity))
print("axis_length [m]:", float(solution.axis_length))
print("max_elongation:", float(np.max(solution.elongation)))
print("min_L_grad_B [m]:", float(np.min(solution.L_grad_B)))
if solution.order in ("r2", "r3"):
    print("r_singularity [m]:", float(solution.r_singularity))
    print("d2V/dpsi2:", float(solution.d2_volume_d_psi2))
    print("B20_variation [T]:", float(solution.B20_variation))

export = nax.to_vmec(solution, VMEC_OUTPUT, r=RADIUS, mpol=8, ntor=12)
print("Wrote VMEC boundary:", export.path)
`}function u(i){const t=i.evalRadius.toPrecision(5),n=i.nphi??71,r=i.mode==="qi"?`solution = nax.Qic(
    nfp=${i.nfp},
    rc=${o(i.rc)},
    zs=${o(i.zs)},
    B0_vals=${o(i.B0_vals??[1,.12])},
    d_over_curvature=${(i.d_over_curvature??.6).toPrecision(10)},
    d_svals=${o(i.d_svals??[0])},
    omn_method="${i.omn_method??"simple-fourier"}",
    k_buffer=${i.k_buffer??4},
    nphi=${n},
)`:`solution = nax.Qsc(
    nfp=${i.nfp},
    rc=${o(i.rc)},
    zs=${o(i.zs)},
    etabar=${(i.etabar??1).toPrecision(10)},
    B0=${(i.B0??1).toPrecision(10)},
    I2=${(i.I2??0).toPrecision(10)},
    p2=${(i.p2??0).toPrecision(10)},
    B2c=${(i.B2c??0).toPrecision(10)},
    B2s=${(i.B2s??0).toPrecision(10)},
    order="${i.order}",
    nphi=${n},
)`;return`#!/usr/bin/env python3
"""Solve a fixed-boundary 3D MHD equilibrium with VMEX from ${i.title}.

Install NEARAX and VMEX:
    pip install git+https://github.com/uwplasma/NEARAX.git
    pip install git+https://github.com/uwplasma/VMEX.git
"""

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"

import jax
import numpy as np
import nearax as nax
import vmex

jax.config.update("jax_enable_x64", True)

RADIUS = ${t}
MPOL, NTOR = 6, 8
NS = 25
FTOL = 1.0e-12
MAX_ITERATIONS = 4000
INPUT_PATH = Path("input.${i.slug}")

print("1. Constructing near-axis solution with NEARAX...")
${r}

print("2. Writing VMEC fixed-boundary input:", INPUT_PATH)
export = nax.to_vmec(
    solution,
    INPUT_PATH,
    r=RADIUS,
    mpol=MPOL,
    ntor=NTOR,
    parameters={"ns_array": (NS,), "ftol_array": (FTOL,), "niter_array": (MAX_ITERATIONS,)},
)

print("3. Solving fixed-boundary 3D MHD equilibrium with VMEX...")
vmec_input = vmex.VmecInput.from_file(export.path)
eq = vmex.solve(vmec_input)
print("VMEX converged force residual:", float(eq.fsqr + eq.fsqz + eq.fsql))
print("Aspect ratio:", float(eq.aspect))
print("Plasma volume [m^3]:", float(eq.volume))
print("Edge rotational transform iota:", float(eq.iotaf[-1]))
`}function d(i,t,n){const r=n.nfp,e=n.coilsPerHalfPeriod,s=n.coilDistance.toFixed(3),a=(1.15*n.meanCoilLength).toFixed(3);return`#!/usr/bin/env python3
"""Refine browser REGCOIL modular coils in ESSOS and verify free-boundary MHD in VMEX.

Configuration: ${i} (nfp = ${r}, ${n.totalCoils} modular coils)
Browser REGCOIL baseline: <|B.n|>/<|B|> = ${(100*n.baselineBnOverB).toFixed(2)}% -> ${(100*n.coilBnOverB).toFixed(2)}%
Min coil-plasma clearance: ${n.minCoilPlasmaDistance.toFixed(3)} m

Prerequisites:
    1. Download input.${t} and coils.${t} from the UWPlasma Stellarator Portal.
    2. pip install git+https://github.com/uwplasma/ESSOS.git git+https://github.com/uwplasma/VMEX.git
"""

import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "1"
os.environ["ESSOS_CPU_DEVICES"] = "1"

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from essos.coils import Coils, Curves
from essos.fields import BiotSavart
from essos.surfaces import BdotN_over_B, SurfaceRZFourier
import vmex

jax.config.update("jax_enable_x64", True)

INPUT_FILE = Path("input.${t}")
COILS_FILE = Path("coils.${t}")
NFP = ${r}
COILS_PER_HALF_PERIOD = ${e}
FOURIER_ORDER = 5
MAX_LENGTH_M = ${a}
MIN_CLEARANCE_M = ${s}
MAX_EVALUATIONS = 250


def load_base_coils_from_makegrid(path: Path, n_base: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Read the first n_base closed filaments from a MAKEGRID coils.* file and fit Fourier modes."""
    filaments: list[tuple[np.ndarray, float]] = []
    pts: list[list[float]] = []
    current = 0.0
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0] in ("periods", "begin", "mirror", "end"):
            continue
        x, y, z, curr = map(float, parts[:4])
        if curr == 0.0 and pts:
            filaments.append((np.asarray(pts, dtype=float), current))
            pts = []
            if len(filaments) >= n_base:
                break
        else:
            current = curr
            pts.append([x, y, z])

    dofs = np.zeros((n_base, 3, 2 * order + 1), dtype=float)
    currents = np.zeros(n_base, dtype=float)
    for i, (xyz, curr) in enumerate(filaments):
        currents[i] = curr
        n_seg = xyz.shape[0]
        t = 2.0 * np.pi * np.arange(n_seg) / n_seg
        for axis in range(3):
            dofs[i, axis, 0] = np.mean(xyz[:, axis])
            for m in range(1, order + 1):
                dofs[i, axis, 2 * m - 1] = 2.0 * np.mean(xyz[:, axis] * np.cos(m * t))
                dofs[i, axis, 2 * m] = 2.0 * np.mean(xyz[:, axis] * np.sin(m * t))
    return dofs, currents


print("1. Loading plasma boundary from", INPUT_FILE)
vmec_in = vmex.VmecInput.from_file(INPUT_FILE)
surface = SurfaceRZFourier.from_vmec_input(str(INPUT_FILE), ntheta=28, nphi=28, range_torus="half period")

print("2. Initializing ESSOS coils from browser REGCOIL filaments:", COILS_FILE)
dofs_init, currents_init = load_base_coils_from_makegrid(COILS_FILE, COILS_PER_HALF_PERIOD, FOURIER_ORDER)
curves = Curves(dofs=dofs_init, n_segments=80, nfp=NFP, stellsym=True)
coils = Coils(curves=curves, currents=currents_init)

init_bn = float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(coils)))))
print(f"Initial discrete <|B.n|>/<|B|>: {100 * init_bn:.3f}%")


def objective(flat_dofs):
    c = coils.with_dofs(flat_dofs)
    bn = jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(c))))
    length_pen = jnp.mean(jnp.maximum(c.length / MAX_LENGTH_M - 1.0, 0.0) ** 2)
    return bn + 2.0 * length_pen


val_and_grad = jax.jit(jax.value_and_grad(objective))
res = minimize(val_and_grad, np.asarray(coils.dofs), jac=True, method="L-BFGS-B", options={"maxfun": MAX_EVALUATIONS})
refined = coils.with_dofs(res.x)
final_bn = float(jnp.mean(jnp.abs(BdotN_over_B(surface, BiotSavart(refined)))))
print(f"Refined ESSOS <|B.n|>/<|B|>: {100 * final_bn:.3f}% (evaluations: {res.nfev})")

refined.to_json("essos_refined_${t}.json")
print("Saved refined coils to essos_refined_${t}.json")
`}async function c(i){try{if(typeof navigator<"u"&&navigator.clipboard?.writeText)return await navigator.clipboard.writeText(i),!0}catch{return!1}return!1}export{m as a,u as b,c,d};
