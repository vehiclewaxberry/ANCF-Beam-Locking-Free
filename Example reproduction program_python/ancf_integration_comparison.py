"""
Nachbagauer (2011) 缩减积分 vs 完全积分对比 (Fig. 8/9)
=====================================================
2-pt Gauss (缩减, 3阶精确) vs 3-pt Gauss (完全, 5阶精确)
缩减积分对RSVQ剪切项的"选择性欠积分"防止了剪切锁定.
完全积分精确计算4阶剪切能, 导致单元过刚, 收敛阶退化.

悬臂梁小变形, 线性化求解 K(0)*q=f.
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
LP = np.array([-1.0, 0.0, 1.0]); LW = np.array([1/3, 4/3, 1/3])


def energy(qa, ne, Le, nn, F_load, gp, gw):
    """RSVQ 势能, RSVQ Gauss阶数由 gp/gw 指定, 厚度 Lobatto 固定."""
    qg = np.zeros(nn * 4, dtype=qa.dtype); qg[4:] = qa
    U = qa.dtype.type(0.0)
    for e in range(ne):
        idx = [n*4+d for n in (2*e, 2*e+1, 2*e+2) for d in range(4)]
        qe = qg[idx]
        ux0, uy0, xe0, ye0 = qe[0], qe[1], qe[2], qe[3]
        ux1, uy1, xe1, ye1 = qe[4], qe[5], qe[6], qe[7]
        ux2, uy2, xe2, ye2 = qe[8], qe[9], qe[10], qe[11]
        for i in range(len(gp)):
            xi = gp[i]*Le/2; dJ = Le/2; w = gw[i]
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
    return U - qa[-3] * F_load


def grad_cs(q, ne, Le, nn, F, gp, gw):
    nd = len(q); g = np.zeros(nd); h = 1e-30
    for k in range(nd):
        qc = q.astype(complex); qc[k] += 1j*h
        g[k] = energy(qc, ne, Le, nn, F, gp, gw).imag / h
    return g


def solve_linear(ne, F, gp, gw):
    nn = 2*ne+1; Le = L/ne; nd = (nn-1)*4
    q0 = np.zeros(nd); eps = 1e-7
    g0 = grad_cs(q0, ne, Le, nn, F, gp, gw)
    Km = np.zeros((nd, nd))
    for j in range(nd):
        ej = np.zeros(nd); ej[j] = eps
        Km[:, j] = (grad_cs(q0+ej, ne, Le, nn, F, gp, gw) - g0) / eps
    Km = 0.5*(Km+Km.T)
    return np.linalg.solve(Km, -g0)


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sep = "=" * 66
    GP2 = np.array([-1/np.sqrt(3), 1/np.sqrt(3)]); GW2 = np.array([1.0, 1.0])
    GP3 = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)]); GW3 = np.array([5/9, 8/9, 5/9])
    Fs = 5e5 * H**3; ref_uy = 8.0990325e-4
    ne_list = [1, 2, 4, 8]

    print(sep)
    print("  RSVQ: 缩减积分 (2-pt) vs 完全积分 (3-pt)")
    print(f"  小变形 F = {Fs:.2e} N, MAPLE ref = {ref_uy:.7e}")
    print(sep)

    err_2pt = []; err_3pt = []
    for ne in ne_list:
        nd = (2*ne+1-1)*4
        t0 = time.time(); q2 = solve_linear(ne, Fs, GP2, GW2); dt2 = time.time()-t0
        t0 = time.time(); q3 = solve_linear(ne, Fs, GP3, GW3); dt3 = time.time()-t0
        e2 = abs(q2[-3]-ref_uy)/ref_uy; e3 = abs(q3[-3]-ref_uy)/ref_uy
        err_2pt.append(e2); err_3pt.append(e3)
        print(f"  ne={ne:2d} ({nd:2d}DOF): "
              f"2pt uy={q2[-3]:.8e} err={e2:.2e} ({dt2:.1f}s) | "
              f"3pt uy={q3[-3]:.8e} err={e3:.2e} ({dt3:.1f}s)")

    err_2pt = np.array(err_2pt); err_3pt = np.array(err_3pt)
    ne_arr = np.array(ne_list, dtype=float)

    print(f"\n  收敛率 log2(err_n / err_2n):")
    for i in range(len(ne_list)-1):
        r2 = np.log2(err_2pt[i]/err_2pt[i+1]) if err_2pt[i+1] > 1e-16 else float('inf')
        r3 = np.log2(err_3pt[i]/err_3pt[i+1]) if err_3pt[i+1] > 1e-16 else float('inf')
        print(f"    ne {ne_list[i]}->{ne_list[i+1]}:  2pt={r2:.2f}  3pt={r3:.2f}")

    # ── 绘图 ──
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.loglog(ne_arr, err_2pt, 'ro-', ms=9, lw=2.2, label='2-pt Gauss (缩减积分)')
    ax.loglog(ne_arr, err_3pt, 'bs--', ms=9, lw=2.2, label='3-pt Gauss (完全积分)')
    ax.loglog(ne_arr, err_2pt[0]*(ne_arr[0]/ne_arr)**4, 'k-', alpha=0.25, lw=1.5,
              label=r'$O(n^{-4})$')
    ax.loglog(ne_arr, err_3pt[0]*(ne_arr[0]/ne_arr)**2, 'k--', alpha=0.25, lw=1.5,
              label=r'$O(n^{-2})$')
    ax.set_xlabel('单元数 $n$', fontsize=13)
    ax.set_ylabel('相对误差', fontsize=13)
    ax.set_title('RSVQ 缩减积分 vs 完全积分 (剪切锁定效应)\n'
                 'Nachbagauer (2011) Fig. 8/9, 二次ANCF单元', fontsize=13)
    ax.legend(fontsize=11); ax.grid(True, which='both', alpha=0.2)
    ax.set_xticks(ne_arr); ax.set_xticklabels([str(int(n)) for n in ne_arr])
    plt.tight_layout()
    p1 = os.path.join(out_dir, 'integration_comparison.png')
    plt.savefig(p1, dpi=200, bbox_inches='tight')
    print(f"\n  -> {p1}")
    print(sep)
