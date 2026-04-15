"""
Nachbagauer et al. (2011) "A new locking-free formulation for planar, shear
deformable, linear and quadratic beam finite elements based on ANCF"
Multibody Syst Dyn 26:245-263

SymPy 符号推导脚本:
  Part 1: 线性ANCF形函数 S1~S4 (Eq. 7)
  Part 2: 二次ANCF形函数 S1~S6 (Eq. 11)
  Part 3: RSVQ广义应变 Gamma1, Gamma2, K 的符号推导 (Eqs. 26-28)
  Part 4: Timoshenko梁精确解数值验证
"""

import sympy as sp
from sympy import symbols, Rational, simplify, latex, Matrix, sqrt, pprint

# ====================================================================
# Part 1: 线性ANCF形函数 S1~S4 (Eq. 7)
# ====================================================================
print("=" * 70)
print("Part 1: 线性ANCF形函数 S1~S4 (Nachbagauer 2011, Eq. 7)")
print("=" * 70)

xi, eta, le = symbols('xi eta l_e', real=True)

# 线性ANCF: 2 nodes at xi = 0 and xi = l_e
# 位移场 r(xi, eta) = S * q,  每节点4个DOF: [r_x, r_y, r_{x,eta}, r_{y,eta}]
# 形函数矩阵 S = [S1*I, S2*I, S3*I, S4*I], I = 2x2单位阵
# Eq. 7:
S1_lin = 1 - xi / le
S2_lin = eta * (1 - xi / le)
S3_lin = xi / le
S4_lin = eta * xi / le

print("\n线性ANCF形函数 (2节点, 每节点4 DOF):")
print(f"  S1 = {S1_lin}")
print(f"  S2 = {S2_lin}")
print(f"  S3 = {S3_lin}")
print(f"  S4 = {S4_lin}")

# 验证: 节点插值性质
print("\n验证插值性质:")
for name, Si in [("S1", S1_lin), ("S2", S2_lin), ("S3", S3_lin), ("S4", S4_lin)]:
    v00 = Si.subs([(xi, 0), (eta, 0)])
    v10 = Si.subs([(xi, le), (eta, 0)])
    print(f"  {name}(0,0)={v00}, {name}(le,0)={v10}")

# 验证 Partition of Unity (eta=0 时)
pou_lin = simplify((S1_lin + S3_lin).subs(eta, 0))
print(f"\n  Partition of Unity (eta=0): S1 + S3 = {pou_lin}")


# ====================================================================
# Part 2: 二次ANCF形函数 S1~S6 (Eq. 11)
# ====================================================================
print("\n" + "=" * 70)
print("Part 2: 二次ANCF形函数 S1~S6 (Nachbagauer 2011, Eq. 11)")
print("=" * 70)

# 二次ANCF: 3 nodes at xi = 0, l_e/2, l_e
# Eq. 11: 二次Lagrange + 横截面线性
S1_quad = -xi / le + 2 * xi**2 / le**2
S2_quad = eta * (-xi / le + 2 * xi**2 / le**2)
S3_quad = 1 - 4 * xi**2 / le**2
S4_quad = eta * (1 - 4 * xi**2 / le**2)
S5_quad = xi / le + 2 * xi**2 / le**2
S6_quad = eta * (xi / le + 2 * xi**2 / le**2)

print("\n二次ANCF形函数 (3节点, 每节点4 DOF):")
for i, Si in enumerate([S1_quad, S2_quad, S3_quad, S4_quad, S5_quad, S6_quad], 1):
    Si_simplified = simplify(Si)
    print(f"  S{i} = {Si_simplified}")

# 验证: 节点插值性质
print("\n验证节点插值性质 (eta=0):")
nodes = [(0, "xi=0"), (le/2, "xi=le/2"), (le, "xi=le")]
shape_fns_quad = [("S1", S1_quad), ("S3", S3_quad), ("S5", S5_quad)]
for name, Si in shape_fns_quad:
    vals = [simplify(Si.subs([(xi, nd[0]), (eta, 0)])) for nd in nodes]
    print(f"  {name}: " + ", ".join(f"{nodes[j][1]}={vals[j]}" for j in range(3)))

# Partition of Unity
pou_quad = simplify((S1_quad + S3_quad + S5_quad).subs(eta, 0))
print(f"\n  Partition of Unity (eta=0): S1 + S3 + S5 = {pou_quad}")


# ====================================================================
# Part 3: RSVQ广义应变 Gamma1, Gamma2, K 的符号推导 (Eqs. 26-28)
# ====================================================================
print("\n" + "=" * 70)
print("Part 3: RSVQ广义应变符号推导 (Eqs. 26-28)")
print("=" * 70)

# 定义符号变量
r1p, r2p = symbols("r1p r2p", real=True)  # r' = dr/dxi (轴线切向)
r1e, r2e = symbols('r1eta r2eta', real=True)  # r,eta (截面方向)
r1pe, r2pe = symbols("r1peta r2peta", real=True)  # r',eta

# 截面方向矢量的模
r_eta_norm = sqrt(r1e**2 + r2e**2)

# 单位矢量 t1, t2 (Eq. 26)
# t2 = r,eta / |r,eta|  (截面方向单位矢量)
# t1 = [t2_y, -t2_x] 的旋转 → 垂直于截面方向
t2 = Matrix([r1e, r2e]) / r_eta_norm
t1 = Matrix([r2e, -r1e]) / r_eta_norm

print("\n单位矢量定义 (Eq. 26):")
print(f"  t1 (垂直截面) = {t1.T}")
print(f"  t2 (截面方向) = {t2.T}")

# r' 矢量
rp = Matrix([r1p, r2p])

# 广义应变 (Eqs. 27-28)
Gamma1 = simplify(t1.dot(rp) - 1)  # 轴向应变
Gamma2 = simplify(t2.dot(rp))       # 剪切应变

print(f"\n广义应变 (Eqs. 27-28):")
print(f"  Gamma_1 = t1^T * r' - 1 = {Gamma1}")
print(f"  Gamma_2 = t2^T * r'     = {Gamma2}")

# 曲率 K (Eq. 26)
# K = (r,eta x r',eta) / |r,eta|^2
# 2D叉积: a x b = a1*b2 - a2*b1
cross_eta = r1e * r2pe - r2e * r1pe
K_curv = cross_eta / (r1e**2 + r2e**2)

print(f"\n曲率 (Eq. 26):")
print(f"  K = (r_{{1,eta}} * r'_{{2,eta}} - r_{{2,eta}} * r'_{{1,eta}}) / |r,eta|^2")
print(f"  K = {K_curv}")

# 应变能密度 (Eq. 29)
EA, GAks, EI = symbols('EA GA_ks EI', positive=True)
U_RSVQ = Rational(1, 2) * (EA * Gamma1**2 + GAks * Gamma2**2 + EI * K_curv**2)

print(f"\nRSVQ应变能密度 (Eq. 29):")
print(f"  U_RSVQ = 1/2 * (EA*Gamma1^2 + ks*GA*Gamma2^2 + EI*K^2)")

# 验证: 未变形参考构型
print("\n验证未变形参考构型 (r'=(1,0), r,eta=(0,1), r',eta=(0,0)):")
ref_subs = {r1p: 1, r2p: 0, r1e: 0, r2e: 1, r1pe: 0, r2pe: 0}
print(f"  Gamma_1 = {Gamma1.subs(ref_subs)} (应为0)")
print(f"  Gamma_2 = {Gamma2.subs(ref_subs)} (应为0)")
print(f"  K       = {K_curv.subs(ref_subs)} (应为0)")

# 横向应变 (Eq. 30)
print(f"\n横向Green-Lagrange应变 (Eq. 30):")
Eee = Rational(1, 2) * (r1e**2 + r2e**2 - 1)
print(f"  E_eta_eta = 1/2 * (|r,eta|^2 - 1) = {Eee}")
print(f"  未变形时 E_eta_eta = {Eee.subs({r1e: 0, r2e: 1})} (应为0)")


# ====================================================================
# Part 4: Timoshenko梁精确解数值验证
# ====================================================================
print("\n" + "=" * 70)
print("Part 4: Timoshenko梁精确解数值验证")
print("=" * 70)

# 材料参数
L_val = 2.0
H_val = 0.5
W_val = 0.1
E_val = 2.07e11
nu_val = 0.3
G_val = E_val / (2 * (1 + nu_val))
ks_val = 10 * (1 + nu_val) / (12 + 11 * nu_val)
A_val = H_val * W_val
Iz_val = W_val * H_val**3 / 12

print(f"\n材料参数:")
print(f"  L = {L_val} m, H = {H_val} m, W = {W_val} m")
print(f"  E = {E_val:.2e} Pa, nu = {nu_val}")
print(f"  G = {G_val:.6e} Pa")
print(f"  ks = {ks_val:.10f}")
print(f"  A = {A_val} m^2, Iz = {Iz_val:.6e} m^4")

# 载荷
F_small = 5e5 * H_val**3
print(f"\n小变形载荷: F = 5e5 * H^3 = {F_small:.4e} N")

# Timoshenko精确解
uy_bending = F_small * L_val**3 / (3 * E_val * Iz_val)
uy_shear = F_small * L_val / (ks_val * G_val * A_val)
uy_total = uy_bending + uy_shear

print(f"\nTimoshenko精确解分解:")
print(f"  弯曲贡献: u_y^bend  = FL^3/(3EI) = {uy_bending:.10e}")
print(f"  剪切贡献: u_y^shear = FL/(ks*GA)  = {uy_shear:.10e}")
print(f"  总位移:   u_y^total = {uy_total:.10e}")
print(f"  剪切/弯曲比: {uy_shear/uy_bending:.4%}")

# MAPLE参考值
uy_maple = 8.0990325e-4
print(f"\n与MAPLE参考值对比:")
print(f"  MAPLE:      u_y = {uy_maple:.10e}")
print(f"  Timoshenko: u_y = {uy_total:.10e}")
print(f"  差值:       {abs(uy_total - uy_maple):.4e}")
print(f"  相对误差:   {abs(uy_total - uy_maple)/uy_maple:.4e}")

# 符号形式的Timoshenko解
F_sym, L_sym, E_sym, I_sym, ks_sym, G_sym, A_sym = symbols(
    'F L E I k_s G A', positive=True)
uy_sym = F_sym * L_sym**3 / (3 * E_sym * I_sym) + F_sym * L_sym / (ks_sym * G_sym * A_sym)
print(f"\nTimoshenko悬臂梁末端挠度符号公式:")
print(f"  u_y = {uy_sym}")


# ====================================================================
# LaTeX 输出
# ====================================================================
print("\n" + "=" * 70)
print("LaTeX 公式输出")
print("=" * 70)

print("\n% --- 线性ANCF形函数 (Eq. 7) ---")
for i, Si in enumerate([S1_lin, S2_lin, S3_lin, S4_lin], 1):
    print(f"S_{i}^{{\\mathrm{{lin}}}} = {latex(Si)}")

print("\n% --- 二次ANCF形函数 (Eq. 11) ---")
for i, Si in enumerate([S1_quad, S2_quad, S3_quad, S4_quad, S5_quad, S6_quad], 1):
    print(f"S_{i}^{{\\mathrm{{quad}}}} = {latex(Si)}")

print("\n% --- 广义应变 (Eqs. 26-28) ---")
print(f"\\Gamma_1 = {latex(Gamma1)}")
print(f"\\Gamma_2 = {latex(Gamma2)}")
print(f"K = {latex(K_curv)}")

print(f"\n% --- 横向应变 (Eq. 30) ---")
print(f"E_{{\\eta\\eta}} = {latex(Eee)}")

print(f"\n% --- Timoshenko精确解 ---")
print(f"u_y = {latex(uy_sym)}")

print(f"\n% --- RSVQ应变能 (Eq. 29) ---")
print(f"U_{{RSVQ}} = {latex(U_RSVQ)}")

print("\n" + "=" * 70)
print("符号推导完成!")
print("=" * 70)
