"""
Nachbagauer (2011) 三种应变能公式对比 (Table 4, Fig. 7)
=====================================================
标准CM (Sect.4.1): 2D Green-Lagrange + 耦合D矩阵 → Poisson锁定
增强CM (Sect.4.2): D=D0+Dv, Dv仅在eta=0积分 → 部分消除锁定
RSVQ   (Sect.4.3): 广义应变 Gamma1,Gamma2,K → 无锁定

悬臂梁小变形, ne=1,2,4, 线性化求解. 论文大变形数据来自 Table 4.
论文: Nachbagauer et al. (2011) Multibody Syst Dyn 26:245-263
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, time, logging

logging.getLogger('matplotlib').setLevel(logging.ERROR)
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

# ── 材料参数 ──
L = 2.0; H = 0.5; W = 0.1
A = H * W; Iz = W * H**3 / 12
Ev = 2.07e11; nu = 0.3
Gv = Ev / (2 * (1 + nu)); ks = 10 * (1 + nu) / (12 + 11 * nu)
c_ps = Ev / (1 - nu**2)  # plane stress modulus

# Gauss/Lobatto points
GP2 = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]); GW2 = np.array([1.0, 1.0])
GP3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)]); GW3 = np.array([5/9, 8/9, 5/9])
LP = np.array([-1.0, 0.0, 1.0]); LW = np.array([1/3, 4/3, 1/3])


# ═══════════════════════════════════════════════════════════════
# 三种能量函数
# ═══════════════════════════════════════════════════════════════
def _shape(xi, Le):
    """二次Lagrange形函数及导数."""
    p0 = -xi/Le+2*xi**2/Le**2; p1 = 1-4*xi**2/Le**2; p2 = xi/Le+2*xi**2/Le**2
    d0 = -1/Le+4*xi/Le**2; d1 = -8*xi/Le**2; d2 = 1/Le+4*xi/Le**2
    return (p0, p1, p2), (d0, d1, d2)


def _unpack(qe):
    return (qe[0],qe[1],qe[2],qe[3],
            qe[4],qe[5],qe[6],qe[7],
            qe[8],qe[9],qe[10],qe[11])


def energy_rsvq(qa, ne, Le, nn, F_load):
    """RSVQ (Sect.4.3): 2-pt Gauss + 3-pt Lobatto."""
    qg = np.zeros(nn*4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e,2*e+1,2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0,uy0,xe0,ye0,ux1,uy1,xe1,ye1,ux2,uy2,xe2,ye2 = _unpack(qe)
        for i in range(2):
            xi = GP2[i]*Le/2; dJ = Le/2; w = GW2[i]
            (p0,p1,p2),(d0,d1,d2) = _shape(xi, Le)
            rpx=1+d0*ux0+d1*ux1+d2*ux2; rpy=d0*uy0+d1*uy1+d2*uy2
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            rpex=d0*xe0+d1*xe1+d2*xe2; rpey=d0*ye0+d1*ye1+d2*ye2
            s=rex**2+rey**2; sn=s**0.5
            G1=(rey*rpx-rex*rpy)/sn-1; G2=(rex*rpx+rey*rpy)/sn
            Kc=(rex*rpey-rey*rpex)/s
            U += 0.5*(Ev*A*G1**2+ks*Gv*A*G2**2+Ev*Iz*Kc**2)*w*dJ
        for i in range(3):
            xi = LP[i]*Le/2; dJ = Le/2; w = LW[i]
            (p0,p1,p2),_ = _shape(xi, Le)
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            Eee=0.5*(rex**2+rey**2-1)
            U += 0.5*Ev*A*Eee**2*w*dJ
    return U - qa[-3]*F_load


def energy_cm(qa, ne, Le, nn, F_load):
    """标准CM (Sect.4.1): 2D Green-Lagrange + 耦合D矩阵, 3x3 Gauss."""
    qg = np.zeros(nn*4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e,2*e+1,2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0,uy0,xe0,ye0,ux1,uy1,xe1,ye1,ux2,uy2,xe2,ye2 = _unpack(qe)
        for ixi in range(3):
            xi = GP3[ixi]*Le/2; wxi = GW3[ixi]*Le/2
            (p0,p1,p2),(d0,d1,d2) = _shape(xi, Le)
            rpx0=1+d0*ux0+d1*ux1+d2*ux2; rpy0=d0*uy0+d1*uy1+d2*uy2
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            rpex=d0*xe0+d1*xe1+d2*xe2; rpey=d0*ye0+d1*ye1+d2*ye2
            for ieta in range(3):
                eta = GP3[ieta]*H/2; weta = GW3[ieta]*H/2
                # Deformation gradient at (xi, eta)
                F11 = rpx0+eta*rpex; F21 = rpy0+eta*rpey
                F12 = rex;            F22 = rey
                # Green-Lagrange strains
                E11 = 0.5*(F11**2+F21**2-1)
                E22 = 0.5*(F12**2+F22**2-1)
                gam = F11*F12+F21*F22  # = 2*E12
                # w = 1/2 eps^T D eps, D = c_ps*[[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]]
                w_den = 0.5*c_ps*(E11**2+E22**2+2*nu*E11*E22+0.5*(1-nu)*gam**2)
                U += w_den * W * wxi * weta
    return U - qa[-3]*F_load


def energy_ecm(qa, ne, Le, nn, F_load):
    """增强CM (Sect.4.2): D=D0+Dv, D0全积分, Dv仅eta=0."""
    qg = np.zeros(nn*4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e,2*e+1,2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0,uy0,xe0,ye0,ux1,uy1,xe1,ye1,ux2,uy2,xe2,ye2 = _unpack(qe)
        for ixi in range(3):
            xi = GP3[ixi]*Le/2; wxi = GW3[ixi]*Le/2
            (p0,p1,p2),(d0,d1,d2) = _shape(xi, Le)
            rpx0=1+d0*ux0+d1*ux1+d2*ux2; rpy0=d0*uy0+d1*uy1+d2*uy2
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2
            rpex=d0*xe0+d1*xe1+d2*xe2; rpey=d0*ye0+d1*ye1+d2*ye2
            # D0 part: full 2D integration, D0 = diag(E, E, ks*G)
            for ieta in range(3):
                eta = GP3[ieta]*H/2; weta = GW3[ieta]*H/2
                F11 = rpx0+eta*rpex; F21 = rpy0+eta*rpey
                F12 = rex; F22 = rey
                E11 = 0.5*(F11**2+F21**2-1)
                E22 = 0.5*(F12**2+F22**2-1)
                gam = F11*F12+F21*F22
                w0 = 0.5*(Ev*E11**2+Ev*E22**2+ks*Gv*gam**2)
                U += w0 * W * wxi * weta
            # Dv part: eta=0 only, Dv = c_ps*[[nu^2,nu,0],[nu,nu^2,0],[0,0,0]]
            F11 = rpx0; F21 = rpy0; F12 = rex; F22 = rey
            E11 = 0.5*(F11**2+F21**2-1)
            E22 = 0.5*(F12**2+F22**2-1)
            wv = 0.5*c_ps*(nu**2*(E11**2+E22**2)+2*nu*E11*E22)
            U += wv * W * wxi * H  # * H replaces eta integral
    return U - qa[-3]*F_load


# ═══════════════════════════════════════════════════════════════
# 复步微分 + 线性化求解
# ═══════════════════════════════════════════════════════════════
def grad_cs(q, ne, Le, nn, F, efunc):
    nd = len(q); g = np.zeros(nd); h = 1e-30
    for k in range(nd):
        qc = q.astype(complex); qc[k] += 1j*h
        g[k] = efunc(qc, ne, Le, nn, F).imag / h
    return g


def solve_linear(ne, F, efunc):
    nn = 2*ne+1; Le = L/ne; nd = (nn-1)*4
    q0 = np.zeros(nd); eps = 1e-7
    g0 = grad_cs(q0, ne, Le, nn, F, efunc)
    Km = np.zeros((nd, nd))
    for j in range(nd):
        ej = np.zeros(nd); ej[j] = eps
        Km[:, j] = (grad_cs(q0+ej, ne, Le, nn, F, efunc) - g0) / eps
    Km = 0.5*(Km+Km.T)
    return np.linalg.solve(Km, -g0)


# ═══════════════════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sep = "=" * 68
    Fs = 5e5 * H**3
    ref_uy = 8.0990325e-4  # MAPLE
    ne_list = [1, 2, 4]

    formulations = [
        ("RSVQ",      energy_rsvq, 'C0'),
        ("Standard CM", energy_cm,  'C3'),
        ("Enhanced CM", energy_ecm, 'C2'),
    ]

    print(sep)
    print("  三种应变能公式对比 (Table 4, Fig. 7)")
    print(f"  小变形 F = {Fs:.2e} N, MAPLE ref = {ref_uy:.7e}")
    print(sep)

    results = {}  # {name: [uy_list]}
    for name, efunc, clr in formulations:
        uy_list = []
        for ne in ne_list:
            t0 = time.time()
            q = solve_linear(ne, Fs, efunc)
            dt = time.time() - t0
            uy = q[-3]
            err = abs(uy - ref_uy) / ref_uy
            uy_list.append(uy)
            print(f"  {name:14s} ne={ne}: uy={uy:.8e}  "
                  f"err={err:.2e}  ({dt:.1f}s)")
        results[name] = uy_list
        print()

    # ── 绘图: 小变形收敛 + 论文大变形数据 ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 左图: 小变形收敛
    ne_arr = np.array(ne_list, dtype=float)
    for name, efunc, clr in formulations:
        uy_arr = np.array(results[name])
        err_arr = np.abs(uy_arr - ref_uy) / ref_uy
        err_arr = np.where(err_arr < 1e-15, 1e-15, err_arr)
        ax1.loglog(ne_arr, err_arr, 'o-', color=clr, ms=8, lw=2, label=name)

    ax1.loglog(ne_arr, 0.03*(ne_arr[0]/ne_arr)**4, 'k-', alpha=0.2, lw=1.5,
               label=r'$O(n^{-4})$')
    ax1.loglog(ne_arr, 0.03*(ne_arr[0]/ne_arr)**2, 'k--', alpha=0.2, lw=1.5,
               label=r'$O(n^{-2})$')
    ax1.set_xlabel('单元数 $n$', fontsize=13)
    ax1.set_ylabel('相对误差', fontsize=13)
    ax1.set_title('小变形收敛对比\n$F = 5 \\times 10^5 H^3$ N', fontsize=12)
    ax1.legend(fontsize=10); ax1.grid(True, which='both', alpha=0.2)
    ax1.set_xticks(ne_arr); ax1.set_xticklabels([str(int(n)) for n in ne_arr])

    # 右图: 论文 Table 4 大变形数据 (2000 linear elements)
    table4_names = ['Standard CM\n(Sect.4.1)', 'Enhanced CM\n(Sect.4.2)',
                    'RSVQ\n(Sect.4.3)', 'MAPLE\n(exact)']
    table4_uy = [0.6626850, 0.7152418, 0.7105683, 0.71056859]
    table4_clr = ['C3', 'C2', 'C0', 'gray']

    bars = ax2.bar(table4_names, table4_uy, color=table4_clr, alpha=0.7,
                   edgecolor='black', lw=0.8)
    ax2.axhline(y=0.71056859, color='gray', ls='--', lw=1, alpha=0.5)
    for b, v in zip(bars, table4_uy):
        ax2.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.4f}',
                 ha='center', fontsize=10)
    ax2.set_ylabel('末端挠度 $u_y$ (m)', fontsize=13)
    ax2.set_title('大变形公式对比 (Table 4)\n'
                  '$F = 5 \\times 10^8 H^3$ N, 2000 线性单元', fontsize=12)
    ax2.set_ylim(0.62, 0.73)
    ax2.grid(True, axis='y', alpha=0.2)

    fig.suptitle('Nachbagauer (2011) Poisson 锁定: 三种应变能公式对比',
                 fontsize=14, y=1.02)
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'formulation_comparison.png')
    plt.savefig(p1, dpi=200, bbox_inches='tight')
    print(f"  -> {p1}")

    # 总结
    print(f"\n  论文 Table 4 大变形 (2000 linear elem, F=5e8*H^3):")
    print(f"    Standard CM: uy = 0.6627 (锁定, 偏低 6.7%)")
    print(f"    Enhanced CM: uy = 0.7152 (偏高 0.66%)")
    print(f"    RSVQ:        uy = 0.7106 (正确)")
    print(f"    MAPLE:       uy = 0.7106")
    print(sep)
