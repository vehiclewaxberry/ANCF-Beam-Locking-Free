"""
Nachbagauer (2011) ANCF 悬臂梁变形构型可视化 — 2 单元高精度版
==============================================================
图1 deformation_comparison_ne2.png : 小变形 vs 大变形 (1x2 子图)
图2 deformation_progressive_ne2.png: 5级渐进加载 (plasma colormap)

配置: ne=2 二次ANCF单元 (8 活跃DOF, 8x8 Hessian)
求解: 复步微分梯度 + 中心差分Hessian + Newton-Raphson (机器精度)
自包含脚本, 不依赖外部模块

论文: Nachbagauer et al. (2011) Multibody Syst Dyn 26:245-263
RSVQ: Gamma1 = t1^T r' - 1, Gamma2 = t2^T r', K = (r,eta x r',eta)/|r,eta|^2
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, logging

logging.getLogger('matplotlib').setLevel(logging.ERROR)
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════
# 材料参数 (Sect. 5.1, Table 1)
# ═══════════════════════════════════════════════════════════════
L  = 2.0;   H  = 0.5;   W  = 0.1
A  = H * W; Iz = W * H**3 / 12
Ev = 2.07e11; nu = 0.3
Gv = Ev / (2 * (1 + nu))
ks = 10 * (1 + nu) / (12 + 11 * nu)

NE = 2  # 2 个二次单元

# 积分格式: 2-pt Gauss (RSVQ, p.257) + 3-pt Lobatto (thickness, p.254)
GP = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]); GW = np.array([1.0, 1.0])
LP = np.array([-1.0, 0.0, 1.0]);              LW = np.array([1/3, 4/3, 1/3])


# ═══════════════════════════════════════════════════════════════
# 势能函数 (complex-step compatible, Eqs. 26-30)
# ═══════════════════════════════════════════════════════════════
def energy(qa, ne, Le, nn, F_load):
    """总势能 Pi = U_RSVQ(Eq.29) + U_thickness(Eq.30) - F*uy.
    支持 complex dtype (用于复步微分)."""
    qg = np.zeros(nn * 4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e, 2*e+1, 2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0, uy0, xe0, ye0 = qe[0], qe[1], qe[2], qe[3]
        ux1, uy1, xe1, ye1 = qe[4], qe[5], qe[6], qe[7]
        ux2, uy2, xe2, ye2 = qe[8], qe[9], qe[10], qe[11]
        # RSVQ strain energy (2-pt Gauss reduced integration)
        for i in range(2):
            xi = GP[i]*Le/2; dJ = Le/2; w = GW[i]
            p0 = -xi/Le + 2*xi**2/Le**2
            p1 = 1 - 4*xi**2/Le**2
            p2 = xi/Le + 2*xi**2/Le**2
            d0 = -1/Le + 4*xi/Le**2
            d1 = -8*xi/Le**2
            d2 = 1/Le + 4*xi/Le**2
            rpx = 1 + d0*ux0 + d1*ux1 + d2*ux2
            rpy = d0*uy0 + d1*uy1 + d2*uy2
            rex = p0*xe0 + p1*xe1 + p2*xe2
            rey = 1 + p0*ye0 + p1*ye1 + p2*ye2
            rpex = d0*xe0 + d1*xe1 + d2*xe2
            rpey = d0*ye0 + d1*ye1 + d2*ye2
            s = rex**2 + rey**2; sn = s**0.5  # 用 **0.5 避免 np.sqrt 复数分支
            G1 = (rey*rpx - rex*rpy)/sn - 1   # Eq. 27
            G2 = (rex*rpx + rey*rpy)/sn        # Eq. 27
            Kc = (rex*rpey - rey*rpex)/s       # Eq. 26
            U += 0.5*(Ev*A*G1**2 + ks*Gv*A*G2**2 + Ev*Iz*Kc**2)*w*dJ
        # Thickness strain energy (3-pt Lobatto nodal integration)
        for i in range(3):
            xi = LP[i]*Le/2; dJ = Le/2; w = LW[i]
            p0 = -xi/Le + 2*xi**2/Le**2
            p1 = 1 - 4*xi**2/Le**2
            p2 = xi/Le + 2*xi**2/Le**2
            rex = p0*xe0 + p1*xe1 + p2*xe2
            rey = 1 + p0*ye0 + p1*ye1 + p2*ye2
            Eee = 0.5*(rex**2 + rey**2 - 1)   # Eq. 30
            U += 0.5*Ev*A*Eee**2*w*dJ
    return U - qa[-3] * F_load


# ═══════════════════════════════════════════════════════════════
# 复步微分梯度 & Hessian
# ═══════════════════════════════════════════════════════════════
def gradient(q, ne, Le, nn, F):
    """复步微分梯度: dPi/dq_k = Im[Pi(q + ih*e_k)] / h."""
    nd = len(q); g = np.zeros(nd); h = 1e-30
    for k in range(nd):
        qc = q.astype(complex); qc[k] += 1j * h
        g[k] = energy(qc, ne, Le, nn, F).imag / h
    return g


def hessian(q, ne, Le, nn, F):
    """复步梯度 + 中心差分 -> Hessian (精度 ~eps^2 ~ 1e-14)."""
    nd = len(q); Hm = np.zeros((nd, nd)); eps = 1e-7
    for j in range(nd):
        ej = np.zeros(nd); ej[j] = eps
        Hm[:, j] = (gradient(q + ej, ne, Le, nn, F)
                     - gradient(q - ej, ne, Le, nn, F)) / (2 * eps)
    return 0.5 * (Hm + Hm.T)


# ═══════════════════════════════════════════════════════════════
# Newton-Raphson 求解器
# ═══════════════════════════════════════════════════════════════
def solve(ne, F_load, n_steps=1, tol=1e-12, max_iter=50,
          q0=None, F_start=0.0):
    """增量 Newton-Raphson 求解器.

    参数:
      ne       : 单元数
      F_load   : 目标末端载荷
      n_steps  : 载荷步数 (小变形=1, 大变形=10)
      tol      : 梯度范数收敛容限
      max_iter : 每步最大 Newton 迭代次数
      q0       : 初始 DOF 向量 (暖启动用)
      F_start  : 起始载荷 (暖启动时为上一级已收敛的载荷值)
    """
    nn = 2*ne + 1; Le = L / ne; nd = (nn - 1) * 4
    if q0 is None:
        q = np.zeros(nd)
    else:
        q = q0.copy()
    dF = (F_load - F_start) / n_steps

    for step in range(1, n_steps + 1):
        Fc = F_start + dF * step
        for it in range(max_iter):
            g = gradient(q, ne, Le, nn, Fc)
            if np.linalg.norm(g) < tol:
                break
            Kt = hessian(q, ne, Le, nn, Fc)
            q = q + np.linalg.solve(Kt, -g)
    return q


# ═══════════════════════════════════════════════════════════════
# 变形几何重建
# ═══════════════════════════════════════════════════════════════
def reconstruct(qa, ne, npts=25):
    """从 DOF 向量重建中心线 + 上下边界.

    截面方向: r,eta = (0,1) + sum_n phi_n * (uxe_n, uye_n)
    上下边界: 中心线 +/- (H/2) * r,eta / |r,eta| (归一化)
    每单元 npts 个采样点.
    """
    nn = 2*ne + 1; Le = L / ne
    qg = np.zeros(nn * 4); qg[4:] = qa
    cl, up, lo = [], [], []
    for e in range(ne):
        idx = [n*4+d for n in (2*e, 2*e+1, 2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0, uy0, xe0, ye0 = qe[0], qe[1], qe[2], qe[3]
        ux1, uy1, xe1, ye1 = qe[4], qe[5], qe[6], qe[7]
        ux2, uy2, xe2, ye2 = qe[8], qe[9], qe[10], qe[11]
        for xi_v in np.linspace(-Le/2, Le/2, npts, endpoint=(e == ne-1)):
            # 二次 Lagrange 形函数 (Eq. 11, local coords)
            p0 = -xi_v/Le + 2*xi_v**2/Le**2
            p1 = 1 - 4*xi_v**2/Le**2
            p2 = xi_v/Le + 2*xi_v**2/Le**2
            # 中心线变形位置
            x0 = (e + 0.5) * Le + xi_v
            xd = x0 + p0*ux0 + p1*ux1 + p2*ux2
            yd = p0*uy0 + p1*uy1 + p2*uy2
            # 截面方向 r,eta (参考构型: (0,1))
            rx = p0*xe0 + p1*xe1 + p2*xe2
            ry = 1 + p0*ye0 + p1*ye1 + p2*ye2
            # 归一化截面方向
            rn = (rx**2 + ry**2)**0.5
            s = H / 2
            cl.append([xd, yd])
            up.append([xd + s*rx/rn, yd + s*ry/rn])
            lo.append([xd - s*rx/rn, yd - s*ry/rn])
    return np.array(cl), np.array(up), np.array(lo)


# ═══════════════════════════════════════════════════════════════
# 绘图辅助
# ═══════════════════════════════════════════════════════════════
def draw_beam(ax, cl, up, lo, color, alpha=0.2, label=None, lw=1.5,
              sec_every=5):
    """绘制填充梁 + 截面线."""
    ax.fill(np.r_[up[:, 0], lo[::-1, 0]],
            np.r_[up[:, 1], lo[::-1, 1]],
            color=color, alpha=alpha)
    ax.plot(up[:, 0], up[:, 1], '-', color=color, lw=lw)
    ax.plot(lo[:, 0], lo[:, 1], '-', color=color, lw=lw)
    ax.plot(cl[:, 0], cl[:, 1], '--', color=color, lw=0.7, alpha=0.5)
    ax.plot([up[0, 0], lo[0, 0]], [up[0, 1], lo[0, 1]],
            '-', color=color, lw=lw)
    ax.plot([up[-1, 0], lo[-1, 0]], [up[-1, 1], lo[-1, 1]],
            '-', color=color, lw=lw)
    for i in range(0, len(cl), sec_every):
        ax.plot([lo[i, 0], up[i, 0]], [lo[i, 1], up[i, 1]],
                '-', color=color, lw=0.5, alpha=0.4)
    if label:
        ax.plot([], [], '-', color=color, lw=2, label=label)


# ═══════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    ne = NE
    nd = (2*ne + 1 - 1) * 4   # 8 DOF

    sep = "=" * 64
    print(sep)
    print(f"  ANCF 变形可视化 -- {ne} 二次单元 (高精度复步微分)")
    print(f"  材料: L={L}, H={H}, E={Ev:.2e}, nu={nu}, ks={ks:.4f}")
    print(f"  DOF: {nd} (节点0固支, Hessian {nd}x{nd})")
    print(sep)

    Fs = 5e5 * H**3   # 小变形 Table 1
    Fl = 5e8 * H**3   # 大变形 Table 3
    ref_rx = [0, L, L, 0, 0]
    ref_ry = [-H/2]*2 + [H/2]*2 + [-H/2]

    # ────────────────────────────────────────────
    # 求解
    # ────────────────────────────────────────────
    print(f"\n  [1/2] 小变形 F={Fs:.2e} N (Newton, tol=1e-12)...",
          end=" ", flush=True)
    t0 = time.time()
    qs = solve(ne, Fs, n_steps=1, tol=1e-12)
    print(f"uy = {qs[-3]:.10e}  ({time.time()-t0:.1f}s)")

    print(f"  [2/2] 大变形 F={Fl:.2e} N (Newton, 10步, tol=1e-8)...",
          end=" ", flush=True)
    t0 = time.time()
    ql = solve(ne, Fl, n_steps=10, tol=1e-8)
    print(f"uy = {ql[-3]:.8f}  ({time.time()-t0:.1f}s)")

    # 重建几何
    cls, ups, los = reconstruct(qs, ne)
    cll, upl, lol = reconstruct(ql, ne)

    # ────────────────────────────────────────────
    # 图1: deformation_comparison_ne2.png
    # ────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    for ax in (ax1, ax2):
        ax.plot(ref_rx, ref_ry, 'k--', lw=1, alpha=0.3)
        ax.fill(ref_rx, ref_ry, color='gray', alpha=0.06)

    # -- 左: 小变形 --
    draw_beam(ax1, cls, ups, los, 'C0', 0.3,
              f'变形构型 ($u_y$ = {qs[-3]:.4e} m)')
    ax1.fill_between([-0.08, 0], [-H/2-0.02]*2, [H/2+0.02]*2,
                     color='gray', alpha=0.3, hatch='///')
    ax1.annotate('', xy=(L+0.03, 0.15), xytext=(L+0.03, -0.05),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax1.text(L+0.07, 0.06, '$F$', color='red', fontsize=13)
    ax1.set_title(f'小变形: $F = {Fs:.2e}$ N\n'
                  f'论文参考: $u_y$ = 8.0990325e-4 m (MAPLE)', fontsize=11)
    ax1.set_xlabel('$x$ (m)'); ax1.set_ylabel('$y$ (m)')
    ax1.set_aspect('equal'); ax1.legend(fontsize=10); ax1.grid(True, alpha=0.15)

    # -- 右: 大变形 --
    draw_beam(ax2, cll, upl, lol, 'C3', 0.3,
              f'变形构型 ($u_y$ = {ql[-3]:.4f} m)')
    ax2.fill_between([-0.12, 0], [-H/2-0.1]*2, [H/2+0.1]*2,
                     color='gray', alpha=0.3, hatch='///')
    tip_x, tip_y = cll[-1, 0], cll[-1, 1]
    ax2.annotate('', xy=(tip_x+0.03, tip_y+0.2),
                 xytext=(tip_x+0.03, tip_y-0.1),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax2.text(tip_x+0.08, tip_y+0.06, '$F$', color='red', fontsize=13)
    ax2.set_title(f'大变形: $F = {Fl:.2e}$ N\n'
                  f'论文参考: $u_y$ = 0.70834 m (Table 3, 2 elem)',
                  fontsize=11)
    ax2.set_xlabel('$x$ (m)'); ax2.set_ylabel('$y$ (m)')
    ax2.set_aspect('equal'); ax2.legend(fontsize=10); ax2.grid(True, alpha=0.15)

    fig.suptitle(
        f'Nachbagauer (2011) ANCF 悬臂梁变形\n'
        f'(2 Quadratic Elements, 高精度复步微分)',
        fontsize=13, y=1.03)
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'deformation_comparison_ne2.png')
    plt.savefig(p1, dpi=200, bbox_inches='tight')
    print(f"\n  -> {p1}")

    # ────────────────────────────────────────────
    # 图2: deformation_progressive_ne2.png (5级渐进加载)
    # ────────────────────────────────────────────
    print(f"\n  渐进加载 (5级, 增量Newton暖启动):")
    F_levels = np.array([1e8, 2e8, 5e8, 1e9, 2e9]) * H**3
    cmap = plt.cm.plasma

    fig2, ax = plt.subplots(figsize=(10, 7))
    ax.plot(ref_rx, ref_ry, 'k--', lw=1.2, alpha=0.3, label='参考构型')
    ax.fill(ref_rx, ref_ry, color='gray', alpha=0.06)
    ax.fill_between([-0.15, 0], [-H/2-0.3]*2, [H/2+0.3]*2,
                    color='gray', alpha=0.3, hatch='///')

    q_prev = np.zeros(nd)
    F_prev = 0.0
    for i, F_val in enumerate(F_levels):
        color = cmap(i / (len(F_levels) - 1))
        # 载荷步数: 根据增量大小, 暖启动后每步 ~2e7 N
        dF_inc = F_val - F_prev
        n_steps_i = max(3, int(np.ceil(dF_inc / 2e7)))

        print(f"    [{i+1}/5] F={F_val:.2e} N ({n_steps_i} steps)...",
              end=" ", flush=True)
        t0 = time.time()
        q = solve(ne, F_val, n_steps=n_steps_i, tol=1e-8,
                  max_iter=50, q0=q_prev, F_start=F_prev)
        dt = time.time() - t0
        cl_i, up_i, lo_i = reconstruct(q, ne)

        lbl = f'$F$ = {F_val:.2e} N  ($u_y$ = {q[-3]:.4f} m)'
        draw_beam(ax, cl_i, up_i, lo_i, color, 0.15, lbl, sec_every=8)
        print(f"uy = {q[-3]:.4f}  ({dt:.1f}s)")

        q_prev = q
        F_prev = F_val

    ax.annotate('', xy=(L+0.05, 0.3), xytext=(L+0.05, -0.2),
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    ax.text(L+0.12, 0.06, '$F$', color='red', fontsize=15)
    ax.set_xlabel('$x$ (m)', fontsize=13)
    ax.set_ylabel('$y$ (m)', fontsize=13)
    ax.set_title(
        f'ANCF 悬臂梁渐进加载\n'
        f'(2 Quadratic Elements, 高精度复步微分)', fontsize=13)
    ax.set_aspect('equal')
    ax.legend(fontsize=9, loc='lower left')
    ax.grid(True, alpha=0.15)
    plt.tight_layout()
    p2 = os.path.join(out_dir, 'deformation_progressive_ne2.png')
    plt.savefig(p2, dpi=200, bbox_inches='tight')
    print(f"  -> {p2}")

    # ────────────────────────────────────────────
    # 验证
    # ────────────────────────────────────────────
    ref_uy_maple = 8.0990325e-4
    ref_uy_2elem = 0.70833713
    err_s = abs(qs[-3] - ref_uy_maple)
    err_l = abs(ql[-3] - ref_uy_2elem)

    print(f"\n{sep}")
    print(f"  验证:")
    print(f"    小变形 uy = {qs[-3]:.10e}")
    print(f"      MAPLE参考  = {ref_uy_maple:.10e}")
    print(f"      绝对误差   = {err_s:.4e}  {'PASS' if err_s < 1e-9 else 'FAIL'}")
    print(f"    大变形 uy = {ql[-3]:.8f}")
    print(f"      Table 3 (2 elem) = {ref_uy_2elem:.8f}")
    print(f"      绝对误差   = {err_l:.4e}  {'PASS' if err_l < 1e-3 else 'FAIL'}")

    ok1 = os.path.isfile(p1)
    ok2 = os.path.isfile(p2)
    print(f"    {os.path.basename(p1)}: {'OK' if ok1 else 'MISSING'}")
    print(f"    {os.path.basename(p2)}: {'OK' if ok2 else 'MISSING'}")
    print(sep)
