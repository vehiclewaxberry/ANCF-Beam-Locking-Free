"""
Nachbagauer (2011) 简支梁特征频率分析 (Sect. 5.2, Table 5)
==========================================================
二次ANCF单元, RSVQ应变能, 一致质量矩阵.
广义特征值问题: K*phi = omega^2 * M * phi

材料参数 (Table 5, 与悬臂梁不同!):
  L=2m, H=0.4m, W=0.4m, rho=7850 kg/m^3, E=1e9 Pa, nu=0.3

边界条件 (简支):
  左端 (node 0): ux=0, uy=0 (截面梯度自由)
  右端 (末节点): uy=0

论文: Nachbagauer et al. (2011) Multibody Syst Dyn 26:245-263
"""

import numpy as np
from scipy.linalg import eigh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, logging

logging.getLogger('matplotlib').setLevel(logging.ERROR)
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ═══════════════════════════════════════════════════════════════
# 材料参数 (Table 5, Sect. 5.2 — 与悬臂梁算例不同!)
# ═══════════════════════════════════════════════════════════════
L = 2.0; H = 0.4; W = 0.4
A = H * W; Iz = W * H**3 / 12
Ev = 1e9; nu = 0.3
Gv = Ev / (2 * (1 + nu)); ks = 10 * (1 + nu) / (12 + 11 * nu)
rho = 7850.0

GP = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]); GW = np.array([1.0, 1.0])
LP = np.array([-1.0, 0.0, 1.0]); LW = np.array([1/3, 4/3, 1/3])


# ═══════════════════════════════════════════════════════════════
# RSVQ 能量函数 (全DOF版本, 无固定BC)
# ═══════════════════════════════════════════════════════════════
def energy_full(q_all, ne, Le, nn):
    """RSVQ 应变能, 全DOF (complex-step compatible), F=0."""
    U = q_all.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e, 2*e+1, 2*e+2) for d in range(4)]
        qe = q_all[idx]
        ux0, uy0, xe0, ye0 = qe[0], qe[1], qe[2], qe[3]
        ux1, uy1, xe1, ye1 = qe[4], qe[5], qe[6], qe[7]
        ux2, uy2, xe2, ye2 = qe[8], qe[9], qe[10], qe[11]
        for i in range(2):
            xi = GP[i]*Le/2; dJ = Le/2; w = GW[i]
            p0 = -xi/Le+2*xi**2/Le**2; p1 = 1-4*xi**2/Le**2; p2 = xi/Le+2*xi**2/Le**2
            d0 = -1/Le+4*xi/Le**2; d1 = -8*xi/Le**2; d2 = 1/Le+4*xi/Le**2
            rpx = 1+d0*ux0+d1*ux1+d2*ux2; rpy = d0*uy0+d1*uy1+d2*uy2
            rex = p0*xe0+p1*xe1+p2*xe2; rey = 1+p0*ye0+p1*ye1+p2*ye2
            rpex = d0*xe0+d1*xe1+d2*xe2; rpey = d0*ye0+d1*ye1+d2*ye2
            s = rex**2+rey**2; sn = s**0.5
            G1 = (rey*rpx-rex*rpy)/sn-1; G2 = (rex*rpx+rey*rpy)/sn
            Kc = (rex*rpey-rey*rpex)/s
            U += 0.5*(Ev*A*G1**2+ks*Gv*A*G2**2+Ev*Iz*Kc**2)*w*dJ
        for i in range(3):
            xi = LP[i]*Le/2; dJ = Le/2; w = LW[i]
            p0 = -xi/Le+2*xi**2/Le**2; p1 = 1-4*xi**2/Le**2; p2 = xi/Le+2*xi**2/Le**2
            rex = p0*xe0+p1*xe1+p2*xe2; rey = 1+p0*ye0+p1*ye1+p2*ye2
            Eee = 0.5*(rex**2+rey**2-1)
            U += 0.5*Ev*A*Eee**2*w*dJ
    return U


# ═══════════════════════════════════════════════════════════════
# 刚度矩阵: Hessian of U at q=0 (全DOF)
# ═══════════════════════════════════════════════════════════════
def build_stiffness(ne):
    """K = d^2U/dq^2 at q=0, 全DOF (nn*4 x nn*4)."""
    nn = 2*ne + 1; Le = L / ne; nd = nn * 4
    q0 = np.zeros(nd); eps = 1e-7; h = 1e-30

    def grad_k(q):
        g = np.zeros(nd)
        for k in range(nd):
            qc = q.astype(complex); qc[k] += 1j*h
            g[k] = energy_full(qc, ne, Le, nn).imag / h
        return g

    g0 = grad_k(q0)
    Km = np.zeros((nd, nd))
    for j in range(nd):
        ej = np.zeros(nd); ej[j] = eps
        Km[:, j] = (grad_k(q0 + ej) - g0) / eps
    return 0.5 * (Km + Km.T)


# ═══════════════════════════════════════════════════════════════
# 一致质量矩阵
# ═══════════════════════════════════════════════════════════════
def build_mass(ne):
    """ANCF 一致质量矩阵 M = rho*W * int int S^T S d_xi d_eta.

    S(xi,eta) 是 2x(nn*4) 形函数矩阵:
      位移DOF: phi_n(xi)
      梯度DOF: eta * phi_n(xi)
    eta积分: int_(-H/2)^(H/2) 1 deta = H,
             int eta deta = 0,
             int eta^2 deta = H^3/12.
    故 M 有块对角结构:
      位移-位移: rho*A * int phi_k * phi_m dxi
      梯度-梯度: rho*Iz * int phi_k * phi_m dxi
      位移-梯度: 0 (因 int eta = 0)
    """
    nn = 2*ne + 1; Le = L / ne
    M = np.zeros((nn*4, nn*4))
    # 3-pt Gauss for exact integration of phi_k*phi_m (quartic)
    gp = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    gw = np.array([5/9, 8/9, 5/9])

    for e in range(ne):
        nodes = [2*e, 2*e+1, 2*e+2]
        for ig in range(3):
            xi = gp[ig] * Le/2; wt = gw[ig] * Le/2
            p = np.array([
                -xi/Le + 2*xi**2/Le**2,
                1 - 4*xi**2/Le**2,
                xi/Le + 2*xi**2/Le**2
            ])
            for k in range(3):
                for m in range(3):
                    pm = p[k] * p[m] * wt
                    nk = nodes[k]; nm = nodes[m]
                    # Displacement DOFs: rho*A * phi_k*phi_m
                    M[nk*4,   nm*4  ] += rho * A * pm
                    M[nk*4+1, nm*4+1] += rho * A * pm
                    # Slope DOFs: rho*Iz * phi_k*phi_m
                    M[nk*4+2, nm*4+2] += rho * Iz * pm
                    M[nk*4+3, nm*4+3] += rho * Iz * pm
    return M


# ═══════════════════════════════════════════════════════════════
# 边界条件 + 特征值求解
# ═══════════════════════════════════════════════════════════════
def solve_eigenfreq(ne):
    """简支梁特征频率: K*phi = omega^2 * M * phi."""
    nn = 2*ne + 1
    K_full = build_stiffness(ne)
    M_full = build_mass(ne)

    # 简支BC: 左端 ux=uy=0 (DOF 0,1), 右端 uy=0 (DOF (nn-1)*4+1)
    constrained = [0, 1, (nn-1)*4 + 1]
    free = [i for i in range(nn*4) if i not in constrained]

    K_red = K_full[np.ix_(free, free)]
    M_red = M_full[np.ix_(free, free)]

    # 广义特征值: K*phi = lambda*M*phi, lambda = omega^2
    eigvals, eigvecs = eigh(K_red, M_red)

    # 只取正特征值
    pos = eigvals > 1e-6
    eigvals = eigvals[pos]
    eigvecs = eigvecs[:, pos]

    omega = np.sqrt(eigvals)  # rad/s
    return omega, eigvecs, free


# ═══════════════════════════════════════════════════════════════
# 模态分类
# ═══════════════════════════════════════════════════════════════
def classify_mode(eigvec, free_dofs, nn):
    """模态分类: 用质量加权DOF能量判断主导模态类型.

    位移DOF权重 rho*A, 梯度DOF权重 rho*Iz.
    弯曲: uy占主导; 轴向: ux占主导; 厚度: 纯梯度DOF占主导.
    """
    full_vec = np.zeros(nn * 4)
    full_vec[free_dofs] = eigvec

    ux_e = 0.0; uy_e = 0.0; sxe = 0.0; sye = 0.0
    for n in range(nn):
        ux_e += A * full_vec[n*4]**2
        uy_e += A * full_vec[n*4+1]**2
        sxe  += Iz * full_vec[n*4+2]**2
        sye  += Iz * full_vec[n*4+3]**2

    total = ux_e + uy_e + sxe + sye
    if total < 1e-30:
        return "zero"

    # 弯曲 = uy 位移 + y方向梯度旋转
    bend_frac = (uy_e + sxe) / total   # uy + uxe(截面旋转)
    axial_frac = ux_e / total
    thick_frac = sye / total            # uye = 纯厚度变化

    if bend_frac > 0.5:
        return "bending"
    elif axial_frac > 0.4:
        return "axial"
    elif thick_frac > 0.4:
        return "thickness"
    else:
        return "mixed"


# ═══════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sep = "=" * 66

    print(sep)
    print("  简支梁特征频率分析 (Sect. 5.2, Table 5)")
    print(f"  L={L}, H={H}, W={W}, rho={rho}, E={Ev:.0e}, nu={nu}")
    print(f"  A={A}, Iz={Iz:.6e}, ks={ks:.4f}")
    print(sep)

    # Euler-Bernoulli 解析参考
    omega_eb1 = (np.pi/L)**2 * np.sqrt(Ev*Iz/(rho*A))
    omega_ax1 = np.pi/L * np.sqrt(Ev/rho)
    print(f"\n  Euler-Bernoulli 解析参考:")
    print(f"    1st bending:  omega = {omega_eb1:.3f} rad/s")
    print(f"    1st axial:    omega = {omega_ax1:.3f} rad/s")

    # Table 5 参考值 (1 quadratic element)
    ref_bend1 = 105.148
    ref_axial1 = 281.373
    print(f"\n  论文 Table 5 参考 (1 quadratic elem):")
    print(f"    1st bending:  {ref_bend1} rad/s")
    print(f"    1st axial:    {ref_axial1} rad/s")

    # 计算不同单元数
    for ne in [1, 2, 4]:
        print(f"\n  ne = {ne}:")
        t0 = time.time()
        omega, evecs, free = solve_eigenfreq(ne)
        dt = time.time() - t0
        nn = 2*ne + 1

        print(f"    (计算耗时 {dt:.1f}s, {len(omega)} 个正特征频率)")
        n_show = min(12, len(omega))
        print(f"    {'#':>4}  {'omega (rad/s)':>14}  {'f (Hz)':>10}  {'类型':>8}")
        print(f"    {'─'*46}")
        for i in range(n_show):
            mode_type = classify_mode(evecs[:, i], free, nn)
            print(f"    {i+1:4d}  {omega[i]:14.3f}  {omega[i]/(2*np.pi):10.3f}  "
                  f"{mode_type:>8}")

    # ── 绘图: 频率谱 ──
    fig, ax = plt.subplots(figsize=(10, 6))

    ne_plot = [1, 2, 4]
    colors = ['C0', 'C1', 'C3']
    for idx, ne in enumerate(ne_plot):
        omega, evecs, free = solve_eigenfreq(ne)
        nn = 2*ne + 1
        n_show = min(10, len(omega))
        modes = list(range(1, n_show+1))
        freqs = omega[:n_show]
        types = [classify_mode(evecs[:, i], free, nn) for i in range(n_show)]

        ax.scatter(modes, freqs, s=80, c=colors[idx], zorder=3,
                   label=f'{ne} elem ({nn} nodes)')

    # 参考线
    ax.axhline(y=ref_bend1, color='gray', ls='--', alpha=0.4)
    ax.text(0.3, ref_bend1*1.05, f'Table 5 bend1={ref_bend1}', fontsize=9, color='gray')
    ax.axhline(y=ref_axial1, color='gray', ls=':', alpha=0.4)
    ax.text(0.3, ref_axial1*1.05, f'Table 5 axial1={ref_axial1}', fontsize=9, color='gray')

    ax.set_xlabel('模态编号', fontsize=13)
    ax.set_ylabel('特征频率 $\\omega$ (rad/s)', fontsize=13)
    ax.set_title('简支梁特征频率谱\n(Nachbagauer 2011, Table 5, 二次ANCF + RSVQ)',
                 fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'eigenfrequency_spectrum.png')
    plt.savefig(p1, dpi=200, bbox_inches='tight')
    print(f"\n  -> {p1}")
    print(sep)
