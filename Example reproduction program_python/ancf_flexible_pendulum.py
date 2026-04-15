"""
ANCF 柔性摆动力学仿真 — Gerstmayr & Shabana (2006) Benchmark
============================================================
Sect. 7.2: Flexible pendulum, initially horizontal with angular velocity.

Parameters: L=2m, ρA=0.1 kg/m, EA=10000 N, EI=0.5 N·m², ω₀=4 rad/s
4 quadratic ANCF elements, RSVQ strain energy, RK4 time integration

References:
  Gerstmayr & Shabana (2006) Nonlinear Dyn 45:109-130
  Nachbagauer et al. (2011) Multibody Syst Dyn 26:245-263
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import os, time

matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════
# Gerstmayr & Shabana (2006) Sect. 7.2 — macroscopic parameters
# ═══════════════════════════════════════════════════════════════
L      = 2.0          # beam length [m]
rhoA   = 0.1          # linear mass density [kg/m]
EA     = 10000.0      # axial stiffness [N]
EI     = 0.5          # bending stiffness [N·m²]
nu     = 0.3          # Poisson's ratio
ks     = 10*(1+nu)/(12+11*nu)       # shear correction factor
ksGA   = ks * EA / (2*(1+nu))       # shear stiffness [N]
rhoI   = 5e-4         # rotational inertia per unit length [kg·m]
                       # (artificially raised from physical 5e-6 for RK4 stability)
g_acc  = 9.81         # gravity [m/s²]
omega0 = 4.0          # initial angular velocity [rad/s]

NE     = 4            # number of quadratic ANCF elements
dt     = 1e-4         # time step [s]
T_end  = 2.0          # simulation time [s]
n_save = 120          # number of saved frames

# Quadrature rules
GP = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]); GW = np.array([1.0, 1.0])
LP = np.array([-1.0, 0.0, 1.0]); LW = np.array([1/3, 4/3, 1/3])


# ═══════════════════════════════════════════════════════════════
# RSVQ strain energy (macroscopic parameters: EA, ksGA, EI)
# ═══════════════════════════════════════════════════════════════
def energy(qa, ne, Le, nn):
    """RSVQ strain energy U(q), complex-step compatible."""
    qg = np.zeros(nn * 4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e, 2*e+1, 2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0,uy0,xe0,ye0 = qe[0],qe[1],qe[2],qe[3]
        ux1,uy1,xe1,ye1 = qe[4],qe[5],qe[6],qe[7]
        ux2,uy2,xe2,ye2 = qe[8],qe[9],qe[10],qe[11]
        # 2-pt Gauss for RSVQ terms (Eq. 29)
        for i in range(2):
            xi=GP[i]*Le/2; dJ=Le/2; w=GW[i]
            p0=-xi/Le+2*xi**2/Le**2; p1=1-4*xi**2/Le**2; p2=xi/Le+2*xi**2/Le**2
            d0=-1/Le+4*xi/Le**2; d1=-8*xi/Le**2; d2=1/Le+4*xi/Le**2
            rpx=1+d0*ux0+d1*ux1+d2*ux2; rpy=d0*uy0+d1*uy1+d2*uy2
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            rpex=d0*xe0+d1*xe1+d2*xe2; rpey=d0*ye0+d1*ye1+d2*ye2
            s=rex**2+rey**2; sn=s**0.5
            G1=(rey*rpx-rex*rpy)/sn-1; G2=(rex*rpx+rey*rpy)/sn
            K=(rex*rpey-rey*rpex)/s
            U += 0.5*(EA*G1**2 + ksGA*G2**2 + EI*K**2)*w*dJ
        # 3-pt Lobatto for thickness terms (Eq. 30)
        for i in range(3):
            xi=LP[i]*Le/2; dJ=Le/2; w=LW[i]
            p0=-xi/Le+2*xi**2/Le**2; p1=1-4*xi**2/Le**2; p2=xi/Le+2*xi**2/Le**2
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            Eee=0.5*(rex**2+rey**2-1)
            U += 0.5*EA*Eee**2*w*dJ
    return U


def internal_force(q, ne, Le, nn):
    """Internal force vector Q_int = dU/dq (complex-step gradient)."""
    nd = len(q); f = np.zeros(nd); h = 1e-30
    for k in range(nd):
        qc = q.astype(complex); qc[k] += 1j*h
        f[k] = energy(qc, ne, Le, nn).imag / h
    return f


# ═══════════════════════════════════════════════════════════════
# Consistent mass matrix (constant — ANCF core advantage)
# ═══════════════════════════════════════════════════════════════
def build_mass_matrix(ne):
    """ANCF consistent mass matrix using macroscopic rhoA and rhoI.

    Displacement-displacement: rhoA * integral(phi_k * phi_m dxi)
    Slope-slope:               rhoI * integral(phi_k * phi_m dxi)
    """
    nn = 2*ne + 1; Le = L / ne
    M = np.zeros((nn*4, nn*4))
    # 3-pt Gauss for exact integration of phi_k*phi_m (degree-4 polynomial)
    gp3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    gw3 = np.array([5/9, 8/9, 5/9])

    for e in range(ne):
        nodes = [2*e, 2*e+1, 2*e+2]
        for ig in range(3):
            xi = gp3[ig] * Le/2; wt = gw3[ig] * Le/2
            p = np.array([
                -xi/Le + 2*xi**2/Le**2,
                1 - 4*xi**2/Le**2,
                xi/Le + 2*xi**2/Le**2
            ])
            for k in range(3):
                for m in range(3):
                    pm = p[k] * p[m] * wt
                    nk, nm = nodes[k], nodes[m]
                    # Displacement-displacement: rhoA * integral(phi_k * phi_m dxi)
                    M[nk*4,   nm*4  ] += rhoA * pm  # ux-ux
                    M[nk*4+1, nm*4+1] += rhoA * pm  # uy-uy
                    # Slope-slope: rhoI * integral(phi_k * phi_m dxi)
                    M[nk*4+2, nm*4+2] += rhoI * pm  # uxe-uxe
                    M[nk*4+3, nm*4+3] += rhoI * pm  # uye-uye
    return M


# ═══════════════════════════════════════════════════════════════
# Gravity load vector (constant)
# ═══════════════════════════════════════════════════════════════
def build_gravity_force(ne):
    """Gravity force Q_grav using macroscopic rhoA.

    Only uy displacement DOFs have contribution.
    """
    nn = 2*ne + 1; Le = L / ne
    F_grav = np.zeros(nn * 4)
    gp3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    gw3 = np.array([5/9, 8/9, 5/9])

    for e in range(ne):
        nodes = [2*e, 2*e+1, 2*e+2]
        for ig in range(3):
            xi = gp3[ig] * Le/2; wt = gw3[ig] * Le/2
            p = np.array([
                -xi/Le + 2*xi**2/Le**2,
                1 - 4*xi**2/Le**2,
                xi/Le + 2*xi**2/Le**2
            ])
            for k in range(3):
                F_grav[nodes[k]*4 + 1] += -rhoA * g_acc * p[k] * wt
    return F_grav


# ═══════════════════════════════════════════════════════════════
# Geometry reconstruction (for visualization)
# ═══════════════════════════════════════════════════════════════
def reconstruct(qa, ne, npts=20):
    """Reconstruct beam centerline from active DOFs (absolute coordinates)."""
    nn = 2*ne+1; Le = L/ne
    qg = np.zeros(nn*4); qg[4:] = qa
    pts = []
    for e in range(ne):
        idx = [n*4+d for n in (2*e,2*e+1,2*e+2) for d in range(4)]
        qe = qg[idx]
        for xi_v in np.linspace(-Le/2, Le/2, npts, endpoint=(e==ne-1)):
            p0=-xi_v/Le+2*xi_v**2/Le**2
            p1=1-4*xi_v**2/Le**2
            p2=xi_v/Le+2*xi_v**2/Le**2
            x0 = (e+0.5)*Le + xi_v  # reference x-coordinate
            xd = x0 + p0*qe[0]+p1*qe[4]+p2*qe[8]
            yd = p0*qe[1]+p1*qe[5]+p2*qe[9]
            pts.append([xd, yd])
    return np.array(pts)


# ═══════════════════════════════════════════════════════════════
# RK4 time integration
# ═══════════════════════════════════════════════════════════════
def simulate(ne, T, dt_sim):
    """Flexible pendulum RK4 dynamics simulation.

    Equation of motion: M*q_ddot + Q_int(q) = Q_grav
    -> q_ddot = M_inv * (Q_grav - Q_int(q))

    First-order ODE system:
      dq/dt = v
      dv/dt = M_inv * (Q_grav - Q_int(q))
    """
    nn = 2*ne + 1; Le = L / ne
    nd = (nn - 1) * 4  # active DOFs (node 0 is clamped)

    # Precompute constants (ANCF core advantage!)
    print("    Building mass matrix...", end=" ", flush=True)
    M_full = build_mass_matrix(ne)
    F_grav_full = build_gravity_force(ne)

    # Remove clamped node DOFs (node 0: DOF 0,1,2,3)
    free = list(range(4, nn*4))
    M_red = M_full[np.ix_(free, free)]
    F_grav_red = F_grav_full[free]
    M_inv = np.linalg.inv(M_red)  # precompute M_inv (constant!)
    print(f"M_inv precomputed ({nd}x{nd})")

    # Precompute M_inv * Q_grav (constant vector)
    Minv_Fgrav = M_inv @ F_grav_red

    def accel(q):
        """Acceleration: a = M_inv * (Q_grav - Q_int(q))."""
        Q_int = internal_force(q, ne, Le, nn)
        return Minv_Fgrav - M_inv @ Q_int

    # Initial conditions: beam horizontal (q=0), angular velocity omega0
    q = np.zeros(nd)
    v = np.zeros(nd)
    for node_idx in range(1, nn):
        s_n = node_idx * Le / 2  # reference x-coordinate
        i = (node_idx - 1) * 4   # active DOF index
        v[i + 1] = -omega0 * s_n   # downward velocity
        v[i + 2] = omega0           # cross-section rotation rate

    n_steps = int(T / dt_sim)
    save_every = max(1, n_steps // n_save)

    # Compute initial tip position
    pts0 = reconstruct(q, ne)
    tip0 = pts0[-1]

    # Initial energy
    E_kin0 = 0.5 * v @ M_red @ v
    E_str0 = float(energy(q, ne, Le, nn))
    E_grav0 = -F_grav_red @ q

    # Storage
    t_hist = [0.0]
    tip_x_hist = [tip0[0]]
    tip_y_hist = [tip0[1]]
    energy_hist = [E_kin0 + E_str0 + E_grav0]
    snapshots = [(0.0, q.copy())]

    print(f"    Starting time integration: T={T}s, dt={dt_sim}, {n_steps} steps")
    print(f"    Initial kinetic energy: {E_kin0:.6f} J")
    t0 = time.time()

    for step in range(1, n_steps + 1):
        # RK4
        k1v = accel(q)
        k1q = v

        k2v = accel(q + 0.5*dt_sim*k1q)
        k2q = v + 0.5*dt_sim*k1v

        k3v = accel(q + 0.5*dt_sim*k2q)
        k3q = v + 0.5*dt_sim*k2v

        k4v = accel(q + dt_sim*k3q)
        k4q = v + dt_sim*k3v

        q = q + dt_sim/6 * (k1q + 2*k2q + 2*k3q + k4q)
        v = v + dt_sim/6 * (k1v + 2*k2v + 2*k3v + k4v)

        t_cur = step * dt_sim

        if step % save_every == 0 or step == n_steps:
            # Tip position
            pts = reconstruct(q, ne)
            tip = pts[-1]
            t_hist.append(t_cur)
            tip_x_hist.append(tip[0])
            tip_y_hist.append(tip[1])

            # Energy: E_kinetic + E_strain + E_gravity
            E_kin = 0.5 * v @ M_red @ v
            E_str = float(energy(q, ne, Le, nn))
            E_grav = -F_grav_red @ q
            energy_hist.append(E_kin + E_str + E_grav)

            snapshots.append((t_cur, q.copy()))

            if step % (save_every * 10) == 0:
                elapsed = time.time() - t0
                print(f"      t={t_cur:.4f}s  tip=({tip[0]:.4f}, {tip[1]:.4f})  "
                      f"E_total={E_kin+E_str+E_grav:.4e}  [{elapsed:.1f}s]")

    elapsed = time.time() - t0
    print(f"    Simulation complete! Total time {elapsed:.1f}s")

    return (np.array(t_hist), np.array(tip_x_hist), np.array(tip_y_hist),
            np.array(energy_hist), snapshots)


# ═══════════════════════════════════════════════════════════════
# Main program
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    ne = NE

    sep = "=" * 66
    print(sep)
    print("  ANCF Flexible Pendulum — Gerstmayr & Shabana (2006) Sect. 7.2")
    print(f"  {ne} quadratic ANCF elements, RSVQ strain energy, RK4 integration")
    print(sep)

    # Beam parameter analysis
    flex_ratio = rhoA * g_acc * L**3 / EI
    omega1_approx = (1.875)**2 / L**2 * np.sqrt(EI / rhoA)
    T_period = 2*np.pi / omega1_approx
    total_mass = rhoA * L
    E_kin_init = 0.5 * rhoA * omega0**2 * L**3 / 3  # rigid-body approximation

    print(f"\n  Parameters (Gerstmayr & Shabana 2006, Sect. 7.2):")
    print(f"    L = {L} m, rhoA = {rhoA} kg/m, EA = {EA} N, EI = {EI} N-m^2")
    print(f"    ksGA = {ksGA:.1f} N, rhoI = {rhoI} kg-m")
    print(f"    omega0 = {omega0} rad/s, g = {g_acc} m/s^2")
    print(f"  Flexibility ratio rhoA*g*L^3/EI = {flex_ratio:.1f}")
    print(f"  Approx 1st bending freq omega1 = {omega1_approx:.2f} rad/s")
    print(f"  Initial kinetic energy (rigid approx) = {E_kin_init:.4f} J")
    print(f"  Total mass = {total_mass:.4f} kg")
    print(f"  Simulation: T = {T_end}s, dt = {dt}, NE = {ne}")

    # --- Run simulation ---
    print(f"\n  Starting simulation...")
    t_hist, tip_x, tip_y, E_hist, snaps = simulate(ne, T_end, dt)

    # --- Plot 1: 2x2 comparison (pendulum_gerstmayr_comparison.png) ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Tip x-position
    ax = axes[0, 0]
    ax.plot(t_hist, tip_x, 'C0-', lw=1.5)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Tip $x$ (m)', fontsize=12)
    ax.set_title('(a) Tip x-position', fontsize=12)
    ax.grid(True, alpha=0.3)

    # (b) Tip y-position
    ax = axes[0, 1]
    ax.plot(t_hist, tip_y, 'C3-', lw=1.5)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Tip $y$ (m)', fontsize=12)
    ax.set_title('(b) Tip y-position', fontsize=12)
    ax.grid(True, alpha=0.3)

    # (c) Tip trajectory (x-y)
    ax = axes[1, 0]
    ax.plot(tip_x, tip_y, 'C1-', lw=1.2, alpha=0.7)
    ax.plot(tip_x[0], tip_y[0], 'go', ms=8, label='Start')
    ax.plot(tip_x[-1], tip_y[-1], 'rs', ms=8, label='End')
    ax.set_xlabel('Tip $x$ (m)', fontsize=12)
    ax.set_ylabel('Tip $y$ (m)', fontsize=12)
    ax.set_title('(c) Tip trajectory', fontsize=12)
    ax.set_aspect('equal')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # (d) Energy conservation
    ax = axes[1, 1]
    E0 = E_hist[0] if abs(E_hist[0]) > 1e-20 else E_hist[1]
    if abs(E0) > 1e-20:
        E_rel = (E_hist - E0) / abs(E0)
        ax.plot(t_hist, E_rel, 'k-', lw=1.2)
        ax.set_ylabel('$(E - E_0) / |E_0|$', fontsize=12)
    else:
        ax.plot(t_hist, E_hist, 'k-', lw=1.2)
        ax.set_ylabel('Total Energy', fontsize=12)
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_title('(d) Energy conservation', fontsize=12)
    ax.grid(True, alpha=0.3)

    fig.suptitle('ANCF Flexible Pendulum — Gerstmayr & Shabana (2006) Sect. 7.2\n'
                 f'{ne} Quadratic Elements, EA={EA}, EI={EI}, '
                 f'$\\rho A$={rhoA}, $\\omega_0$={omega0} rad/s',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'pendulum_gerstmayr_comparison.png')
    plt.savefig(p1, dpi=200, bbox_inches='tight')
    print(f"\n  -> {p1}")

    # --- Plot 2: Tip trajectory phase plot with time coloring ---
    fig2, ax2 = plt.subplots(figsize=(10, 8))

    # Create colored line segments
    points = np.array([tip_x, tip_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = plt.Normalize(vmin=t_hist[0], vmax=t_hist[-1])
    lc = LineCollection(segments, cmap='plasma', norm=norm)
    lc.set_array(t_hist[:-1])
    lc.set_linewidth(2)
    ax2.add_collection(lc)

    ax2.plot(tip_x[0], tip_y[0], 'go', ms=10, zorder=5, label='Start')
    ax2.plot(tip_x[-1], tip_y[-1], 'rs', ms=10, zorder=5, label='End')
    ax2.autoscale()
    ax2.set_xlabel('Tip $x$ (m)', fontsize=13)
    ax2.set_ylabel('Tip $y$ (m)', fontsize=13)
    ax2.set_title('Tip Trajectory — Gerstmayr & Shabana (2006) Sect. 7.2\n'
                   f'$\\omega_0$={omega0} rad/s, T={T_end}s', fontsize=13)
    ax2.set_aspect('equal')
    ax2.legend(fontsize=11, loc='best')
    ax2.grid(True, alpha=0.2)
    cbar = plt.colorbar(lc, ax=ax2, label='Time (s)', shrink=0.8)
    plt.tight_layout()
    p2 = os.path.join(out_dir, 'pendulum_gerstmayr_trajectory.png')
    plt.savefig(p2, dpi=200, bbox_inches='tight')
    print(f"  -> {p2}")

    # --- Plot 3: Deformation snapshots (pendulum_snapshots.png) ---
    fig3, ax3 = plt.subplots(figsize=(12, 8))

    n_snaps = min(15, len(snaps))
    snap_indices = np.linspace(0, len(snaps)-1, n_snaps, dtype=int)
    cmap = plt.cm.viridis

    for idx in snap_indices:
        t_s, q_s = snaps[idx]
        pts = reconstruct(q_s, ne)
        color = cmap(idx / (len(snaps)-1))
        alpha = 0.3 + 0.7 * (idx / (len(snaps)-1))
        ax3.plot(pts[:, 0], pts[:, 1], '-', color=color, lw=1.5, alpha=alpha)

    # Clamped end marker
    ax3.plot(0, 0, 'k^', ms=12, zorder=5)
    ax3.fill_between([-0.05, 0], [-0.03, -0.03], [0.03, 0.03],
                     color='gray', alpha=0.4, hatch='///')

    # Reference configuration
    ax3.plot([0, L], [0, 0], 'k--', lw=1, alpha=0.3, label='Reference')

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(vmin=0, vmax=T_end))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax3, label='Time (s)', shrink=0.8)

    ax3.set_xlabel('$x$ (m)', fontsize=13)
    ax3.set_ylabel('$y$ (m)', fontsize=13)
    ax3.set_title('ANCF Flexible Pendulum — Deformation Snapshots\n'
                  f'Gerstmayr & Shabana (2006), {ne} Elements, T={T_end}s, dt={dt}s',
                  fontsize=13)
    ax3.set_aspect('equal')
    ax3.legend(fontsize=10, loc='upper right')
    ax3.grid(True, alpha=0.15)
    plt.tight_layout()
    p3 = os.path.join(out_dir, 'pendulum_snapshots.png')
    plt.savefig(p3, dpi=200, bbox_inches='tight')
    print(f"  -> {p3}")

    # --- Summary ---
    print(f"\n{sep}")
    print(f"  Simulation summary:")
    print(f"    Flexibility ratio rhoA*g*L^3/EI = {flex_ratio:.1f}")
    print(f"    Approx 1st bending freq omega1 = {omega1_approx:.2f} rad/s")
    print(f"    Initial kinetic energy (rigid approx) = {E_kin_init:.4f} J")
    print(f"    Total mass = {total_mass:.4f} kg")
    print(f"    Final tip position: ({tip_x[-1]:.4f}, {tip_y[-1]:.4f}) m")
    if len(E_hist) > 2 and abs(E_hist[0]) > 1e-20:
        E_drift = abs(E_hist[-1] - E_hist[0]) / abs(E_hist[0])
        print(f"    Energy drift: {E_drift:.2e} ({'GOOD' if E_drift < 0.01 else 'CHECK dt'})")
    print(sep)
