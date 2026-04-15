"""
Nachbagauer et al. (2011) "A new locking-free formulation for planar, shear
deformable, linear and quadratic beam finite elements based on ANCF"
Multibody Syst Dyn 26:245-263

完整复现 Table 1 (小变形) 和 Table 3 (大变形) 悬臂梁算例
二次ANCF单元 + Reissner-Simo-Vu-Quoc 应变能 (Sect. 4.3)

核心技术要点 (相比原始有限差分版本的4个修正):
  (1) 广义应变  Γ₁ = t₁ᵀr' - 1,  Γ₂ = t₂ᵀr'             (Eq. 27-28)
  (2) 曲率      K = (r,η × r'η) / |r,η|²                  (Eq. 26)
  (3) 缩减积分: 2-pt Gauss (RSVQ) + 3-pt Lobatto (厚度)    (p.254,257)
  (4) 复步微分 (complex-step) 替代有限差分 → 机器精度梯度
"""

import numpy as np
import time

# ====================================================================
# 1. 材料与几何参数 (Sect. 5.1, Table 1)
# ====================================================================
L  = 2.0       # 梁长 (m)
H  = 0.5       # 梁高 (m)
W  = 0.1       # 梁宽 (m)
A  = H * W     # 截面积
Iz = W * H**3 / 12.0  # 惯性矩

E  = 2.07e11   # 杨氏模量 (Pa)
nu = 0.3       # 泊松比
G  = E / (2.0 * (1.0 + nu))              # 剪切模量
ks = 10.0*(1.0+nu) / (12.0+11.0*nu)      # 剪切修正系数 (Eq. 25)

# ====================================================================
# 2. 积分格式 (Sect. 5, p.254 & p.257)
#    "For the quadratic ANCF beam element, third-order integration
#     rules are used for all terms." (p.257)
#    → 2-pt Gauss = 精确积分3次多项式 = 对4次剪切项的缩减积分
#    厚度项: Lobatto节点积分 (p.254)
# ====================================================================
GP = np.array([-1.0/np.sqrt(3.0), 1.0/np.sqrt(3.0)])   # 2-pt Gauss
GW = np.array([1.0, 1.0])
LP = np.array([-1.0, 0.0, 1.0])                         # 3-pt Lobatto
LW = np.array([1.0/3.0, 4.0/3.0, 1.0/3.0])


# ====================================================================
# 3. 总势能泛函 (Sect. 4.3, Eqs. 26-31)
#    支持 complex dtype (用于复步微分)
# ====================================================================
def energy(qa, ne, Le, nn, F_load):
    """
    总势能 Π = U_RSVQ(Eq.29) + U_thickness(Eq.30) − W_ext

    DOF布局 (Eq. 4): 每个节点 4 个自由度
      q^(n) = [u_x, u_y, u_{x,η}, u_{y,η}]

    参数:
      qa     : 活跃DOF向量 (节点0固支, 其DOF=0不在qa中)
      ne     : 单元数
      Le     : 单元长度
      nn     : 总节点数 = 2*ne + 1
      F_load : 末端竖向载荷
    """
    qg = np.zeros(nn * 4, dtype=qa.dtype)
    qg[4:] = qa
    U = qa.dtype.type(0.0)

    for e in range(ne):
        n1, n2, n3 = 2*e, 2*e+1, 2*e+2
        idx = [n*4+d for n in (n1, n2, n3) for d in range(4)]
        qe = qg[idx]

        # 位移DOF (轴线位置)           横向梯度DOF (截面方向)
        ux0, uy0 = qe[0], qe[1];      uxe0, uye0 = qe[2], qe[3]
        ux1, uy1 = qe[4], qe[5];      uxe1, uye1 = qe[6], qe[7]
        ux2, uy2 = qe[8], qe[9];      uxe2, uye2 = qe[10], qe[11]

        # ─── RSVQ 应变能 (Eq. 29, 2-pt Gauss 缩减积分) ───
        for i in range(2):
            xi = GP[i] * Le/2;  dJ = Le/2;  w = GW[i]

            # 二次Lagrange形函数 (Eq. 11 in local coords)
            p0  = -xi/Le + 2*xi**2/Le**2
            p1  =  1     - 4*xi**2/Le**2
            p2  =  xi/Le + 2*xi**2/Le**2
            dp0 = -1/Le  + 4*xi/Le**2
            dp1 =         -8*xi/Le**2
            dp2 =  1/Le  + 4*xi/Le**2

            # r' = dr/dξ|_{η=0}  (轴线切向, Eq. 9)
            #   参考构型: r₀' = (1, 0)
            rpx = 1 + dp0*ux0 + dp1*ux1 + dp2*ux2
            rpy =     dp0*uy0 + dp1*uy1 + dp2*uy2

            # r,η = dr/dη|_{η=0}  (截面方向, Eq. 9)
            #   参考构型: r₀,η = (0, 1)
            rex =     p0*uxe0 + p1*uxe1 + p2*uxe2
            rey = 1 + p0*uye0 + p1*uye1 + p2*uye2

            # r',η = d²r/(dξdη)|_{η=0}  (用于曲率K)
            rpex = dp0*uxe0 + dp1*uxe1 + dp2*uxe2
            rpey = dp0*uye0 + dp1*uye1 + dp2*uye2

            # |r,η|² 和 |r,η|
            s = rex**2 + rey**2
            sn = s**0.5  # 用 **0.5 避免 np.sqrt 对复数的分支问题

            # 广义应变 (Eqs. 26-28):
            #   t₁ = [r_{2,η}, −r_{1,η}] / |r,η|  (垂直截面方向)
            #   t₂ = r,η / |r,η|                   (截面方向)
            #   Γ₁ = t₁ᵀr' − 1  (轴向应变)
            #   Γ₂ = t₂ᵀr'      (剪切应变)
            #   K  = (r,η × r',η) / |r,η|²  (曲率)
            G1 = (rey*rpx - rex*rpy) / sn - 1     # Eq. 27
            G2 = (rex*rpx + rey*rpy) / sn          # Eq. 27
            K  = (rex*rpey - rey*rpex) / s          # Eq. 26

            # U_RSVQ (Eq. 29)
            U += 0.5 * (E*A*G1**2 + ks*G*A*G2**2 + E*Iz*K**2) * w * dJ

        # ─── 厚度应变能 (Eq. 30, 3-pt Lobatto 节点积分) ───
        for i in range(3):
            xi = LP[i] * Le/2;  dJ = Le/2;  w = LW[i]

            p0 = -xi/Le + 2*xi**2/Le**2
            p1 =  1     - 4*xi**2/Le**2
            p2 =  xi/Le + 2*xi**2/Le**2

            rex =     p0*uxe0 + p1*uxe1 + p2*uxe2
            rey = 1 + p0*uye0 + p1*uye1 + p2*uye2

            # Eηη = ½(|r,η|² − 1)  (Eq. 30, 横向Green-Lagrange应变)
            Eee = 0.5 * (rex**2 + rey**2 - 1)
            # U_thickness (Eq. 30)
            U += 0.5 * E * A * Eee**2 * w * dJ

    # 外力功: 末端节点 y 方向载荷
    return U - qa[-3] * F_load


# ====================================================================
# 4. 复步微分 — 梯度 & Hessian
#    f'(x) = Im[f(x + ih)] / h,  h → 0  (无截断误差)
# ====================================================================
def gradient(q, ne, Le, nn, F_load):
    """复步微分梯度: ∂Π/∂q_k = Im[Π(q + ih·e_k)] / h."""
    nd = len(q);  g = np.zeros(nd);  h = 1e-30
    for k in range(nd):
        qc = q.astype(complex)
        qc[k] += 1j * h
        g[k] = energy(qc, ne, Le, nn, F_load).imag / h
    return g

def hessian(q, ne, Le, nn, F_load):
    """复步梯度 + 中心差分 → Hessian (精度 ~eps² ≈ 1e-14)."""
    nd = len(q);  Hm = np.zeros((nd, nd));  eps = 1e-7
    for j in range(nd):
        ej = np.zeros(nd);  ej[j] = eps
        Hm[:, j] = (gradient(q + ej, ne, Le, nn, F_load)
                   - gradient(q - ej, ne, Le, nn, F_load)) / (2 * eps)
    return 0.5 * (Hm + Hm.T)


# ====================================================================
# 5. Newton-Raphson 求解器 (支持载荷步进)
# ====================================================================
def solve(ne, F_load, n_steps=1, tol=1e-12, max_iter=50):
    """
    增量Newton-Raphson求解器.

    参数:
      ne       : 单元数
      F_load   : 总末端载荷
      n_steps  : 载荷步数 (大变形用10步, 小变形用1步)
      tol      : 梯度范数收敛容限
      max_iter : 每步最大Newton迭代次数
    """
    nn = 2*ne + 1;  Le = L/ne;  nd = (nn-1) * 4
    q = np.zeros(nd)
    dF = F_load / n_steps
    total_iter = 0

    for step in range(1, n_steps + 1):
        Fc = dF * step
        for it in range(max_iter):
            g = gradient(q, ne, Le, nn, Fc)
            gn = np.linalg.norm(g)
            total_iter += 1
            if gn < tol:
                break
            Kt = hessian(q, ne, Le, nn, Fc)
            q = q + np.linalg.solve(Kt, -g)

    return q, total_iter


# ====================================================================
# 6. 主程序: 复现 Table 1 (小变形) & Table 3 (大变形)
# ====================================================================
if __name__ == "__main__":
    sep = "=" * 74
    print(sep)
    print("  Nachbagauer (2011) 悬臂梁复现 — 二次ANCF + RSVQ")
    print("  缩减积分: 2-pt Gauss (RSVQ) + 3-pt Lobatto (厚度)")
    print("  梯度方法: 复步微分 (complex-step, 机器精度)")
    print(sep)
    print(f"  L = {L} m,  H = {H} m,  W = {W} m")
    print(f"  E = {E:.2e} Pa,  ν = {nu},  G = {G:.2e} Pa,  ks = {ks:.6f}")

    timoshenko = lambda F: F*L**3/(3*E*Iz) + F*L/(ks*G*A)

    # ─────────────────────────────────────────────────────
    #  Table 1: 小变形  F = 5×10⁵ h³ N
    # ─────────────────────────────────────────────────────
    Fs = 5e5 * H**3
    ref_ux1 = 1.86982122e-7    # 论文 Table 1, 1 elem
    ref_uy_maple = 8.0990325e-4  # MAPLE 解析解

    print(f"\n  ┌─ Table 1: 小变形  F = {Fs:.4e} N {'─'*20}┐")
    print(f"  │ Timoshenko精确解:  uy = {timoshenko(Fs):.8e}         │")
    print(f"  │ MAPLE参考值:       uy = {ref_uy_maple:.8e}         │")
    print(f"  └{'─'*52}┘")
    print(f"\n  {'#Elem':>6}  {'Displacement ux':>18}  {'Displacement uy':>18}  {'Abs err uy':>12}")
    print("  " + "-" * 62)

    for ne in [1, 2, 4]:
        t0 = time.time()
        q, nit = solve(ne, Fs, n_steps=1, tol=1e-12)
        dt = time.time() - t0
        ux, uy = abs(q[-4]), q[-3]
        err = abs(uy - ref_uy_maple)
        print(f"  {ne:>6}  {ux:>18.8e}  {uy:>18.8e}  {err:>12.4e}  ({dt:.1f}s)")

    print(f"\n  论文 Table 1 (Quadratic ANCF beam element):")
    print(f"       1  1.86982122e-07      8.09903209e-04      4.1e-11")
    print(f"  MAPLE   1.88849160e-07      8.09903250e-04")

    # ─────────────────────────────────────────────────────
    #  Table 3: 大变形  F = 5×10⁸ h³ N
    # ─────────────────────────────────────────────────────
    Fl = 5e8 * H**3
    ref_ux_l = 0.15097114
    ref_uy_l = 0.71056859

    print(f"\n  ┌─ Table 3: 大变形  F = {Fl:.4e} N {'─'*20}┐")
    print(f"  │ MAPLE参考: ux = {ref_ux_l},  uy = {ref_uy_l}       │")
    print(f"  └{'─'*52}┘")
    print(f"\n  {'#Elem':>6}  {'Displacement ux':>18}  {'Displacement uy':>18}  {'Abs err uy':>12}")
    print("  " + "-" * 62)

    for ne in [1, 2, 4]:
        t0 = time.time()
        q, nit = solve(ne, Fl, n_steps=10, tol=1e-8, max_iter=50)
        dt = time.time() - t0
        ux, uy = abs(q[-4]), q[-3]
        err = abs(uy - ref_uy_l)
        print(f"  {ne:>6}  {abs(ux):>18.8e}  {uy:>18.8e}  {err:>12.4e}  ({dt:.1f}s)")

    print(f"\n  论文 Table 3 (Quadratic ANCF beam element):")
    print(f"       1  1.39714170e-01      6.87752420e-01      2.2816e-02")
    print(f"       2  1.50057210e-01      7.08337130e-01      2.2310e-03")
    print(f"       4  1.50909380e-01      7.10409100e-01      1.5900e-04")
    print(f"  MAPLE   1.50971140e-01      7.10568590e-01")
    print(sep)
