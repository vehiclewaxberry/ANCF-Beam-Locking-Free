"""
Nachbagauer et al. (2011) - Linear ANCF Beam Element
=====================================================
Reproduces Table 1, Table 3, and Table 4 of:
"A new locking-free formulation for planar, shear deformable,
linear and quadratic beam finite elements based on ANCF"
Multibody Syst Dyn 26:245-263

Linear ANCF element (Sect. 3.1):
  - 2 nodes per element, 4 DOF per node (Eq. 4-5), 8 DOF per element
  - Shape functions: Eq. 7, defined on xi in [-Le/2, Le/2]
  - Selective reduced integration (p.257):
      RSVQ terms: 1-pt Gauss (xi=0, w=Le)
      Thickness:  2-pt Lobatto (xi=+/-Le/2, w=Le/2)

Three strain energy formulations:
  1. RSVQ       (Sect. 4.3, Eqs. 26-31)
  2. Standard CM (Sect. 4.1, Eqs. 12-18) — exhibits Poisson locking
  3. Enhanced CM (Sect. 4.2, Eqs. 19-22) — locking-free

Solver: Newton-Raphson with load stepping, element-level assembly,
        complex-step gradient (h=1e-30) + forward FD Hessian
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import time
import os

# ============================================================================
# Material and geometry parameters (Sect. 5.1)
# ============================================================================
L_BEAM = 2.0                                       # beam length [m]
H_BEAM = 0.5                                       # beam height [m]
W_BEAM = 0.1                                       # beam width  [m]
E_MOD  = 2.07e11                                   # Young's modulus [Pa]
NU     = 0.3                                        # Poisson's ratio
G_MOD  = E_MOD / (2.0 * (1.0 + NU))               # shear modulus
A_SEC  = H_BEAM * W_BEAM                           # cross-section area
I_SEC  = W_BEAM * H_BEAM**3 / 12.0                # second moment of area
KS     = 10.0 * (1.0 + NU) / (12.0 + 11.0 * NU)  # shear correction factor

F_SMALL = 5e5 * H_BEAM**3   # small deformation tip load [N]
F_LARGE = 5e8 * H_BEAM**3   # large deformation tip load [N]

# MAPLE reference values (from [3])
UY_REF_MAPLE = 8.0990325e-4   # small deformation
UX_REF_LARGE = 0.15097114     # large deformation
UY_REF_LARGE = 0.71056859     # large deformation


# ============================================================================
# Element strain energy: RSVQ (Sect. 4.3, Eqs. 26-31)
# ============================================================================
def energy_rsvq(qt, Le):
    """
    Reissner-Simo-Vu-Quoc strain energy for one linear ANCF element.

    qt : 8-component total coordinate vector (reference + displacement)
         [rx0, ry0, rex0, rey0, rx1, ry1, rex1, rey1]
    Le : element length

    Integration (p.257, selective reduced integration):
      RSVQ terms (Eq. 29): 1-pt Gauss at xi=0, weight = Le
      Thickness  (Eq. 30): 2-pt Lobatto at xi=+-Le/2, weight = Le/2 each
    """
    T = qt.dtype.type
    rx0, ry0, rex0, rey0 = qt[0], qt[1], qt[2], qt[3]
    rx1, ry1, rex1, rey1 = qt[4], qt[5], qt[6], qt[7]

    U = T(0.0)
    iLe = T(1.0) / Le

    # ---- RSVQ strain energy (Eq. 29): 1-pt Gauss at xi=0 ----
    # At xi=0: S1 = S3 = 0.5,  dS1/dxi = -1/Le,  dS3/dxi = 1/Le
    # r' = dr/dxi on axis (eta=0)
    rpx = iLe * (rx1 - rx0)
    rpy = iLe * (ry1 - ry0)

    # r,eta on axis (eta=0) — midpoint average
    rex = T(0.5) * (rex0 + rex1)
    rey = T(0.5) * (rey0 + rey1)

    # r',eta = d(r,eta)/dxi on axis
    rpex = iLe * (rex1 - rex0)
    rpey = iLe * (rey1 - rey0)

    # |r,eta|^2 and |r,eta|
    s  = rex**2 + rey**2
    sn = s ** T(0.5)

    # Generalized strains (Eqs. 26-28)
    Gamma1 = (rey * rpx - rex * rpy) / sn - T(1.0)   # axial  (Eq. 27)
    Gamma2 = (rex * rpx + rey * rpy) / sn              # shear  (Eq. 27)
    K_curv = (rex * rpey - rey * rpex) / s              # curvature (Eq. 26)

    # U_RSVQ (Eq. 29)  —  integration weight = Le  (1-pt Gauss on [-Le/2, Le/2])
    U += T(0.5) * Le * (E_MOD * A_SEC * Gamma1**2
                       + KS * G_MOD * A_SEC * Gamma2**2
                       + E_MOD * I_SEC * K_curv**2)

    # ---- Thickness strain energy (Eq. 30): 2-pt Lobatto ----
    # Points: xi=-Le/2 → (S1=1, S3=0);  xi=+Le/2 → (S1=0, S3=1)
    # Weight = Le/2 each
    hw = T(0.5) * Le

    # Left end: r,eta = node 0 slope
    Eee_L = T(0.5) * (rex0**2 + rey0**2 - T(1.0))
    U += T(0.5) * hw * E_MOD * A_SEC * Eee_L**2

    # Right end: r,eta = node 1 slope
    Eee_R = T(0.5) * (rex1**2 + rey1**2 - T(1.0))
    U += T(0.5) * hw * E_MOD * A_SEC * Eee_R**2

    return U


# ============================================================================
# Element strain energy: Standard CM (Sect. 4.1, Eqs. 12-18)
# ============================================================================
def energy_standard_cm(qt, Le):
    """
    Standard continuum mechanics strain energy (plane stress, Eq. 18).
    Full D matrix with Poisson coupling (Eq. 16) → causes Poisson locking.

    Integration: 1-pt Gauss in xi, 2-pt Gauss in eta over [-H/2, H/2].
    """
    T = qt.dtype.type
    rx0, ry0, rex0, rey0 = qt[0], qt[1], qt[2], qt[3]
    rx1, ry1, rex1, rey1 = qt[4], qt[5], qt[6], qt[7]

    # Plane stress elasticity matrix (Eq. 16)
    coeff = E_MOD / (T(1.0) - NU * NU)
    D11 = coeff
    D12 = coeff * NU
    D22 = coeff
    D33 = coeff * (1.0 - NU) / 2.0

    U = T(0.0)
    iLe = T(1.0) / Le

    # 2-pt Gauss in eta on [-H/2, H/2]: points +/- H/(2*sqrt(3)), weight H/2
    eta_gp = H_BEAM / (2.0 * np.sqrt(3.0))
    w_eta  = H_BEAM / 2.0

    for eta_sign in (-1.0, 1.0):
        eta = T(eta_sign * eta_gp)

        # Deformation gradient F = [dr/dxi | dr/deta]
        # At xi=0: dS1/dxi = -1/Le, dS3/dxi = 1/Le, S1 = S3 = 0.5
        F11 = iLe * ((rx1 - rx0) + eta * (rex1 - rex0))    # dr_x/dxi
        F21 = iLe * ((ry1 - ry0) + eta * (rey1 - rey0))    # dr_y/dxi
        F12 = T(0.5) * (rex0 + rex1)                        # dr_x/deta
        F22 = T(0.5) * (rey0 + rey1)                        # dr_y/deta

        # Green-Lagrange strain: E = 0.5*(F^T F - I)
        E11 = T(0.5) * (F11**2 + F21**2 - T(1.0))
        E22 = T(0.5) * (F12**2 + F22**2 - T(1.0))
        E12 = T(0.5) * (F11 * F12 + F21 * F22)
        gamma_s = T(2.0) * E12  # engineering shear strain

        # Strain energy density
        sed = T(0.5) * (D11 * E11**2 + T(2.0) * D12 * E11 * E22
                       + D22 * E22**2 + D33 * gamma_s**2)

        # Integration weight: Le (xi) * w_eta (eta) * W_BEAM (width)
        U += Le * w_eta * W_BEAM * sed

    return U


# ============================================================================
# Element strain energy: Enhanced CM (Sect. 4.2, Eqs. 19-22)
# ============================================================================
def energy_enhanced_cm(qt, Le):
    """
    Enhanced continuum mechanics strain energy (Eq. 22).
    D = D0 + Dnu split; Poisson effect only at beam axis.

    D0 part:  full area integral with D0 = diag(E, E, ks*G) (Eq. 20)
    Dnu part: midline integral at eta=0 with H factor (Eq. 21-22)
    """
    T = qt.dtype.type
    rx0, ry0, rex0, rey0 = qt[0], qt[1], qt[2], qt[3]
    rx1, ry1, rex1, rey1 = qt[4], qt[5], qt[6], qt[7]

    # D0 diagonal (Eq. 20)
    D0_11 = T(E_MOD)
    D0_22 = T(E_MOD)
    D0_33 = T(KS * G_MOD)

    # Dnu (Eq. 21)
    cnu = E_MOD / (1.0 - NU * NU)
    Dnu_11 = T(cnu * NU * NU)
    Dnu_12 = T(cnu * NU)
    Dnu_22 = T(cnu * NU * NU)

    U = T(0.0)
    iLe = T(1.0) / Le

    # ---- D0 part: full area integral (Eq. 22, first term) ----
    eta_gp = H_BEAM / (2.0 * np.sqrt(3.0))
    w_eta  = H_BEAM / 2.0

    for eta_sign in (-1.0, 1.0):
        eta = T(eta_sign * eta_gp)

        F11 = iLe * ((rx1 - rx0) + eta * (rex1 - rex0))
        F21 = iLe * ((ry1 - ry0) + eta * (rey1 - rey0))
        F12 = T(0.5) * (rex0 + rex1)
        F22 = T(0.5) * (rey0 + rey1)

        E11 = T(0.5) * (F11**2 + F21**2 - T(1.0))
        E22 = T(0.5) * (F12**2 + F22**2 - T(1.0))
        E12 = T(0.5) * (F11 * F12 + F21 * F22)
        gamma_s = T(2.0) * E12

        sed_D0 = T(0.5) * (D0_11 * E11**2 + D0_22 * E22**2
                           + D0_33 * gamma_s**2)
        U += Le * w_eta * W_BEAM * sed_D0

    # ---- Dnu part: midline integral at eta=0 (Eq. 22, second term) ----
    F11 = iLe * (rx1 - rx0)
    F21 = iLe * (ry1 - ry0)
    F12 = T(0.5) * (rex0 + rex1)
    F22 = T(0.5) * (rey0 + rey1)

    E11 = T(0.5) * (F11**2 + F21**2 - T(1.0))
    E22 = T(0.5) * (F12**2 + F22**2 - T(1.0))

    sed_Dnu = T(0.5) * (Dnu_11 * E11**2 + T(2.0) * Dnu_12 * E11 * E22
                        + Dnu_22 * E22**2)
    # Eq. 22: (1/2)*H*integral(eps^T Dnu eps dxi) ← extra H factor
    U += Le * H_BEAM * W_BEAM * sed_Dnu

    return U


# ============================================================================
# Complex-step gradient and forward-FD Hessian (element level)
# ============================================================================
_CS_H = 1e-30

def _elem_grad(energy_func, qt, Le):
    """Gradient of element energy via complex-step differentiation."""
    n = len(qt)
    g = np.empty(n)
    for i in range(n):
        qtc = qt.astype(complex)
        qtc[i] += 1j * _CS_H
        g[i] = energy_func(qtc, Le).imag / _CS_H
    return g


def _elem_hess(energy_func, qt, Le):
    """Hessian via central FD on complex-step gradient (symmetrized)."""
    n = len(qt)
    eps = 1e-7
    Hm = np.empty((n, n))
    for j in range(n):
        qt_p = qt.copy();  qt_p[j] += eps
        qt_m = qt.copy();  qt_m[j] -= eps
        Hm[:, j] = (_elem_grad(energy_func, qt_p, Le)
                   - _elem_grad(energy_func, qt_m, Le)) / (2.0 * eps)
    return 0.5 * (Hm + Hm.T)


# ============================================================================
# Newton-Raphson solver with element assembly and load stepping
# ============================================================================
def solve(ne, F_load, energy_func, n_steps=1, tol=1e-12,
          max_iter=50, verbose=False):
    """
    Solve cantilever beam using Newton-Raphson with element assembly.

    Parameters
    ----------
    ne           : int — number of elements
    F_load       : float — total tip load
    energy_func  : callable — element energy function(qt, Le)
    n_steps      : int — load steps (1 for linear, >1 for large deformation)
    tol          : float — residual norm convergence tolerance
    max_iter     : int — max Newton iterations per step
    verbose      : bool — print iteration info

    Returns
    -------
    ux, uy       : tip displacements (ux = |shortening|, uy = deflection)
    total_iter   : total Newton iterations across all steps
    """
    Le = L_BEAM / ne
    n_free = ne * 4                  # node 0 fixed → ne*4 free DOFs

    # Pre-compute reference coordinates for each element
    q0_all = np.empty((ne, 8))
    for e in range(ne):
        q0_all[e] = [e * Le, 0.0, 0.0, 1.0,
                     (e + 1) * Le, 0.0, 0.0, 1.0]

    # Pre-compute DOF mapping: local (0..7) → free DOF index (-1 if fixed)
    map_all = np.empty((ne, 8), dtype=int)
    for e in range(ne):
        for ln in range(2):
            gn = e + ln
            for d in range(4):
                loc = ln * 4 + d
                gdof = gn * 4 + d
                map_all[e, loc] = gdof - 4 if gdof >= 4 else -1

    # Tip y-DOF index in free DOF vector
    tip_y_idx = 4 * (ne - 1) + 1

    # Pre-allocate sparse matrix arrays (upper bound on entries)
    max_entries = ne * 64
    sp_rows = np.empty(max_entries, dtype=np.int32)
    sp_cols = np.empty(max_entries, dtype=np.int32)
    sp_vals = np.empty(max_entries)

    q = np.zeros(n_free)
    total_iter = 0

    for step in range(1, n_steps + 1):
        F_cur = F_load * step / n_steps

        for it in range(max_iter):
            g_global = np.zeros(n_free)
            sp_idx = 0

            for e in range(ne):
                q0e = q0_all[e]
                mapping = map_all[e]

                # Extract element displacement from global
                qe = np.zeros(8)
                for i in range(8):
                    fi = mapping[i]
                    if fi >= 0:
                        qe[i] = q[fi]

                qt = q0e + qe

                # Element gradient and Hessian
                ge = _elem_grad(energy_func, qt, Le)
                He = _elem_hess(energy_func, qt, Le)

                # Assemble into global
                for i in range(8):
                    fi = mapping[i]
                    if fi < 0:
                        continue
                    g_global[fi] += ge[i]
                    for j in range(8):
                        fj = mapping[j]
                        if fj < 0:
                            continue
                        sp_rows[sp_idx] = fi
                        sp_cols[sp_idx] = fj
                        sp_vals[sp_idx] = He[i, j]
                        sp_idx += 1

            # Residual = internal forces - external forces
            g_global[tip_y_idx] -= F_cur
            rn = np.linalg.norm(g_global)
            total_iter += 1

            if verbose:
                print(f"    step {step}/{n_steps} iter {it:2d}: "
                      f"||R|| = {rn:.6e}")

            if rn < tol:
                break

            # Solve sparse linear system
            K = sparse.coo_matrix(
                (sp_vals[:sp_idx], (sp_rows[:sp_idx], sp_cols[:sp_idx])),
                shape=(n_free, n_free)).tocsc()
            dq = spsolve(K, -g_global)
            q += dq

    # Extract tip displacements
    tip_base = 4 * (ne - 1)
    ux = abs(q[tip_base])
    uy = q[tip_base + 1]

    return ux, uy, total_iter


# ============================================================================
# Load stepping heuristic
# ============================================================================
def _n_steps_for(ne):
    """Heuristic number of load steps for large deformation."""
    if ne <= 4:
        return 20
    elif ne <= 16:
        return 10
    elif ne <= 128:
        return 5
    elif ne <= 512:
        return 3
    else:
        return 2


# ============================================================================
# Table 1: Small deformation, Linear ANCF, RSVQ
# ============================================================================
def run_table1():
    sep = "=" * 76
    print(sep)
    print("  TABLE 1 — Small deformation cantilever (Linear ANCF, RSVQ)")
    print(f"  F = {F_SMALL:.4e} N,  MAPLE ref: uy* = {UY_REF_MAPLE:.8e}")
    print(sep)

    ref = {1: (9.12273046e-8, 6.16666566e-4),
           2: (1.61293091e-7, 7.61594059e-4),
           4: (1.81763233e-7, 7.97825954e-4),
           256: (1.88847418e-7, 8.09900305e-4)}

    ne_list = [1, 2, 4, 256]

    print(f"\n  {'ne':>6}  {'ux':>18}  {'uy':>18}  {'|err uy|':>12}  "
          f"{'ux_ref':>18}  {'uy_ref':>18}  {'time':>6}")
    print("  " + "-" * 100)

    results = {}
    for ne in ne_list:
        t0 = time.time()
        ux, uy, nit = solve(ne, F_SMALL, energy_rsvq,
                            n_steps=1, tol=1e-5, max_iter=20)
        dt = time.time() - t0
        err = abs(uy - UY_REF_MAPLE)
        results[ne] = (ux, uy)

        ux_r, uy_r = ref.get(ne, (None, None))
        ux_s = f"{ux_r:.8e}" if ux_r else "N/A"
        uy_s = f"{uy_r:.8e}" if uy_r else "N/A"
        print(f"  {ne:>6}  {ux:>18.8e}  {uy:>18.8e}  {err:>12.3e}  "
              f"{ux_s:>18}  {uy_s:>18}  {dt:5.1f}s")

    print(f"\n  Paper reference (Table 1, Linear ANCF beam element):")
    for ne in ne_list:
        if ne in ref:
            print(f"    ne={ne:>4}: ux={ref[ne][0]:.8e}  uy={ref[ne][1]:.8e}")
    print(f"  MAPLE:      uy* = {UY_REF_MAPLE:.8e}")

    return results


# ============================================================================
# Table 3: Large deformation, Linear ANCF, RSVQ
# ============================================================================
def run_table3():
    sep = "=" * 76
    print(f"\n{sep}")
    print("  TABLE 3 — Large deformation cantilever (Linear ANCF, RSVQ)")
    print(f"  F = {F_LARGE:.4e} N,  MAPLE ref: uy* = {UY_REF_LARGE}")
    print(sep)

    ref = {1: (0.07140274, 0.54225823),
           2: (0.12379212, 0.65687111),
           4: (0.14346767, 0.69593561),
           8: (0.14904162, 0.70681526),
           16: (0.15048522, 0.70962389),
           1024: (0.15097103, 0.71056837)}

    ne_list = [1, 2, 4, 8, 16, 1024]

    print(f"\n  {'ne':>6}  {'ux':>18}  {'uy':>18}  {'|err uy|':>12}  "
          f"{'ux_ref':>18}  {'uy_ref':>18}  {'time':>6}")
    print("  " + "-" * 100)

    results = {}
    for ne in ne_list:
        ns = _n_steps_for(ne)
        t0 = time.time()
        ux, uy, nit = solve(ne, F_LARGE, energy_rsvq,
                            n_steps=ns, tol=1e-4, max_iter=30)
        dt = time.time() - t0
        err = abs(uy - UY_REF_LARGE)
        results[ne] = (ux, uy)

        ux_r, uy_r = ref.get(ne, (None, None))
        ux_s = f"{ux_r:.8e}" if ux_r else "N/A"
        uy_s = f"{uy_r:.8e}" if uy_r else "N/A"
        print(f"  {ne:>6}  {ux:>18.8e}  {uy:>18.8e}  {err:>12.3e}  "
              f"{ux_s:>18}  {uy_s:>18}  {dt:5.1f}s")

    # Convergence order
    print(f"\n  Convergence orders (O(n^p), expected p=2):")
    for n1, n2 in [(1, 2), (2, 4), (4, 8), (8, 16)]:
        if n1 in results and n2 in results:
            e1 = abs(results[n1][1] - UY_REF_LARGE)
            e2 = abs(results[n2][1] - UY_REF_LARGE)
            if e1 > 0 and e2 > 0:
                p = np.log(e1 / e2) / np.log(n2 / n1)
                print(f"    ne={n1:>4} → ne={n2:>4}: p = {p:.2f}")

    print(f"\n  Paper reference (Table 3, Linear ANCF beam element):")
    for ne in [1, 2, 4, 8, 16, 1024]:
        if ne in ref:
            print(f"    ne={ne:>4}: ux={ref[ne][0]:.8e}  uy={ref[ne][1]:.8e}")
    print(f"  MAPLE:  ux={UX_REF_LARGE}  uy={UY_REF_LARGE}")

    return results


# ============================================================================
# Table 4: Formulation comparison (ne=2000, large deformation)
# ============================================================================
def run_table4(ne=2000):
    sep = "=" * 76
    print(f"\n{sep}")
    print(f"  TABLE 4 — Formulation comparison (ne={ne}, Linear ANCF)")
    print(f"  F = {F_LARGE:.4e} N")
    print(sep)

    ref_data = {"Standard CM": (0.1350387, 0.6626850),
                "Enhanced CM": (0.1581778, 0.7152418),
                "RSVQ":        (0.1509710, 0.7105683)}

    formulations = [("RSVQ",        energy_rsvq),
                    ("Standard CM", energy_standard_cm),
                    ("Enhanced CM", energy_enhanced_cm)]

    ns = _n_steps_for(ne)

    print(f"\n  {'Formulation':>15}  {'ux':>18}  {'uy':>18}  "
          f"{'ux_ref':>18}  {'uy_ref':>18}  {'time':>6}")
    print("  " + "-" * 100)

    results = {}
    for name, func in formulations:
        t0 = time.time()
        ux, uy, nit = solve(ne, F_LARGE, func,
                            n_steps=ns, tol=1e-4, max_iter=30,
                            verbose=False)
        dt = time.time() - t0
        results[name] = (ux, uy)

        ux_r, uy_r = ref_data[name]
        print(f"  {name:>15}  {ux:>18.7f}  {uy:>18.7f}  "
              f"{ux_r:>18.7f}  {uy_r:>18.7f}  {dt:5.0f}s")

    print(f"\n  Paper reference (Table 4, 2000 linear ANCF elements):")
    for name in ["Standard CM", "Enhanced CM", "RSVQ"]:
        ux_r, uy_r = ref_data[name]
        print(f"    {name:>15}: ux={ux_r:.7f}  uy={uy_r:.7f}")
    print(f"  MAPLE reference:     ux={UX_REF_LARGE}  uy={UY_REF_LARGE}")

    return results


# ============================================================================
# Convergence plot: Linear O(n^2) vs Quadratic O(n^4)
# ============================================================================
def make_convergence_plot(table3_results):
    """Generate convergence_linear_vs_quadratic.png (Fig. 6 in paper)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping plot")
        return

    ref = UY_REF_LARGE

    # Linear ANCF data (computed)
    ne_lin = sorted(table3_results.keys())
    err_lin = [abs(table3_results[n][1] - ref) for n in ne_lin]

    # Quadratic ANCF data (Table 3 in paper)
    ne_quad = [1, 2, 4, 8, 16]
    uy_quad = [0.68775242, 0.70833713, 0.71040910, 0.71055828, 0.71056795]
    err_quad = [abs(u - ref) for u in uy_quad]

    # Fully parameterized ANCF [3] (Table 3 in paper)
    ne_fp = [1, 2, 4, 8, 16]
    uy_fp = [0.55810849, 0.66661803, 0.70117342, 0.70829393, 0.71000360]
    err_fp = [abs(u - ref) for u in uy_fp]

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.loglog(ne_lin, err_lin, 'bs-', label='Linear ANCF element',
              markersize=6, linewidth=1.5)
    ax.loglog(ne_quad, err_quad, 'ro-', label='Quadratic ANCF element',
              markersize=6, linewidth=1.5)
    ax.loglog(ne_fp, err_fp, 'g^-', label='Fully parameterized ANCF [3]',
              markersize=6, linewidth=1.5)

    # Reference slope lines
    ne_ref = np.array([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    c2 = err_lin[0] * ne_lin[0]**2
    ax.loglog(ne_ref, c2 * ne_ref.astype(float)**(-2),
              'k--', alpha=0.4, linewidth=1, label=r'$O(n^{-2})$')

    ne_r4 = np.array([1, 2, 4, 8, 16, 32, 64])
    c4 = err_quad[0] * ne_quad[0]**4
    ax.loglog(ne_r4, c4 * ne_r4.astype(float)**(-4),
              'k-.', alpha=0.4, linewidth=1, label=r'$O(n^{-4})$')

    ax.set_xlabel('Number of elements', fontsize=12)
    ax.set_ylabel('Error in tip deflection (m)', fontsize=12)
    ax.set_title('Fig. 6: Convergence — Linear vs Quadratic ANCF\n'
                 '(Reissner-Simo-Vu-Quoc formulation)', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    ax.set_xlim([0.8, 1500])
    ax.set_ylim([1e-9, 1e0])

    plot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'convergence_linear_vs_quadratic.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\n  Convergence plot saved: {plot_path}")


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":
    print("=" * 76)
    print("  Nachbagauer (2011) — Linear ANCF Beam Element Reproduction")
    print("  Complex-step gradient + FD Hessian, element-level assembly")
    print("=" * 76)
    print(f"  L = {L_BEAM} m,  H = {H_BEAM} m,  W = {W_BEAM} m")
    print(f"  E = {E_MOD:.2e} Pa,  nu = {NU},  G = {G_MOD:.2e} Pa")
    print(f"  A = {A_SEC} m^2,  I = {I_SEC:.6e} m^4,  ks = {KS:.6f}")
    print(f"  F_small = {F_SMALL:.4e} N,  F_large = {F_LARGE:.4e} N")

    t_total = time.time()

    # ---- Table 1 ----
    table1 = run_table1()

    # ---- Table 3 ----
    table3 = run_table3()

    # ---- Convergence plot ----
    make_convergence_plot(table3)

    # ---- Table 4 ----
    print("\n  Starting Table 4 (ne=2000, three formulations)...")
    print("  This may take several minutes.\n")
    table4 = run_table4(ne=2000)

    dt_total = time.time() - t_total
    print(f"\n{'=' * 76}")
    print(f"  ALL DONE — total time: {dt_total:.0f}s")
    print(f"{'=' * 76}")
