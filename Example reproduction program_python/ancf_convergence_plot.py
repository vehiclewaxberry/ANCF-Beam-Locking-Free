"""
Nachbagauer et al. (2011) "A new locking-free formulation for planar, shear
deformable, linear and quadratic beam finite elements based on ANCF"
Multibody Syst Dyn 26:245-263

收敛曲线绘图脚本:
  - 使用论文 Table 1 (小变形) 和 Table 3 (大变形) 数据
  - 生成 log-log 收敛图 (对应论文 Fig. 6)
  - 对比三种单元: 二次ANCF O(n^4), 线性ANCF O(n^2), fully parameterized ANCF O(n^2)
  - 保存为 convergence_plot.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 中文字体: SimHei + DejaVu Sans 兜底; 压制 U+2212 字体警告
rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False
import logging
logging.getLogger('matplotlib').setLevel(logging.ERROR)

# ====================================================================
# 论文数据: Table 1 (小变形, F = 5e5*H^3 N)
# MAPLE参考值: uy = 8.0990325e-4 m
# ====================================================================
ref_uy_small = 8.0990325e-4

# Table 1: Quadratic ANCF beam element (二次, 本文提出)
ne_quad = np.array([1, 2, 4, 8])
uy_quad_small = np.array([8.09903209e-4, 8.09903250e-4, 8.09903250e-4, 8.09903250e-4])

# Table 1: Linear ANCF beam element (线性)
ne_lin = np.array([1, 2, 4, 8])
uy_lin_small = np.array([7.85067873e-4, 8.03652520e-4, 8.08118143e-4, 8.09457148e-4])

# Table 1: Fully parameterized ANCF beam element
ne_fp = np.array([1, 2, 4, 8])
uy_fp_small = np.array([7.85067873e-4, 8.03652520e-4, 8.08118143e-4, 8.09457148e-4])

# 计算相对误差
err_quad_small = np.abs(uy_quad_small - ref_uy_small) / ref_uy_small
err_lin_small = np.abs(uy_lin_small - ref_uy_small) / ref_uy_small
err_fp_small = np.abs(uy_fp_small - ref_uy_small) / ref_uy_small

# 替换0误差为极小值以便log-log绘图
err_quad_small = np.where(err_quad_small < 1e-15, 1e-15, err_quad_small)
err_lin_small = np.where(err_lin_small < 1e-15, 1e-15, err_lin_small)
err_fp_small = np.where(err_fp_small < 1e-15, 1e-15, err_fp_small)

# ====================================================================
# 论文数据: Table 3 (大变形, F = 5e8*H^3 N)
# MAPLE参考值: uy = 0.71056859 m
# ====================================================================
ref_uy_large = 0.71056859

# Table 3: Quadratic ANCF beam element
ne_quad_l = np.array([1, 2, 4, 8])
uy_quad_large = np.array([6.87752420e-1, 7.08337130e-1, 7.10409100e-1, 7.10558560e-1])

# Table 3: Linear ANCF beam element
ne_lin_l = np.array([1, 2, 4, 8])
uy_lin_large = np.array([5.18792680e-1, 6.56999260e-1, 6.97645590e-1, 7.07321710e-1])

# Table 3: Fully parameterized ANCF beam element
ne_fp_l = np.array([1, 2, 4, 8])
uy_fp_large = np.array([5.18807830e-1, 6.56996660e-1, 6.97645050e-1, 7.07321690e-1])

err_quad_large = np.abs(uy_quad_large - ref_uy_large) / ref_uy_large
err_lin_large = np.abs(uy_lin_large - ref_uy_large) / ref_uy_large
err_fp_large = np.abs(uy_fp_large - ref_uy_large) / ref_uy_large

# ====================================================================
# 理论收敛斜率参考线
# ====================================================================
ne_ref = np.array([1, 2, 4, 8])
# O(n^4) 参考线 (二次ANCF)
slope4_ref = err_quad_large[0] * (ne_ref[0] / ne_ref) ** 4
# O(n^2) 参考线 (线性/fully parameterized ANCF)
slope2_ref = err_lin_large[0] * (ne_ref[0] / ne_ref) ** 2

# ====================================================================
# 绘图
# ====================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# --- 子图1: 小变形 (Table 1) ---
ax = axes[0]
ax.loglog(ne_quad, err_quad_small, 'ro-', markersize=8, linewidth=2,
          label='二次ANCF (本文)')
ax.loglog(ne_lin, err_lin_small, 'bs--', markersize=8, linewidth=2,
          label='线性ANCF')
ax.loglog(ne_fp, err_fp_small, 'g^-.', markersize=8, linewidth=2,
          label='Fully param. ANCF')

# 参考斜率线
ne_slope = np.array([1, 8])
s2_base = err_lin_small[0]
ax.loglog(ne_slope, s2_base * (ne_slope[0]/ne_slope)**2, 'k--', alpha=0.3,
          linewidth=1.5, label=r'$O(n^{-2})$ 参考线')

ax.set_xlabel('单元数 $n$', fontsize=13)
ax.set_ylabel('相对误差 $|u_y - u_y^{ref}|/u_y^{ref}$', fontsize=13)
ax.set_title('小变形收敛 (Table 1, $F = 5 \\times 10^5 H^3$ N)', fontsize=13)
ax.legend(fontsize=10, loc='best')
ax.grid(True, which='both', alpha=0.3)
ax.set_xticks(ne_ref)
ax.set_xticklabels(ne_ref)

# --- 子图2: 大变形 (Table 3) ---
ax = axes[1]
ax.loglog(ne_quad_l, err_quad_large, 'ro-', markersize=8, linewidth=2,
          label='二次ANCF (本文)')
ax.loglog(ne_lin_l, err_lin_large, 'bs--', markersize=8, linewidth=2,
          label='线性ANCF')
ax.loglog(ne_fp_l, err_fp_large, 'g^-.', markersize=8, linewidth=2,
          label='Fully param. ANCF')

# 参考斜率线
ax.loglog(ne_ref, slope4_ref, 'k-', alpha=0.3, linewidth=1.5,
          label=r'$O(n^{-4})$ 参考线')
ax.loglog(ne_ref, slope2_ref, 'k--', alpha=0.3, linewidth=1.5,
          label=r'$O(n^{-2})$ 参考线')

ax.set_xlabel('单元数 $n$', fontsize=13)
ax.set_ylabel('相对误差 $|u_y - u_y^{ref}|/u_y^{ref}$', fontsize=13)
ax.set_title('大变形收敛 (Table 3, $F = 5 \\times 10^8 H^3$ N)', fontsize=13)
ax.legend(fontsize=10, loc='best')
ax.grid(True, which='both', alpha=0.3)
ax.set_xticks(ne_ref)
ax.set_xticklabels(ne_ref)

fig.suptitle('Nachbagauer (2011) ANCF梁单元收敛性分析 (Fig. 6)', fontsize=15, y=1.02)
plt.tight_layout()

output_path = "c:/Users/stude/Desktop/连续介质力学_NACF梁-几何精确梁/Example reproduction program/convergence_plot.png"
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print(f"收敛图已保存: {output_path}")

# 打印收敛率估计
print("\n收敛率估计 (log2(err_n / err_2n)):")
print(f"\n大变形 (Table 3):")
for i in range(len(ne_quad_l) - 1):
    rate_q = np.log2(err_quad_large[i] / err_quad_large[i+1])
    rate_l = np.log2(err_lin_large[i] / err_lin_large[i+1])
    rate_f = np.log2(err_fp_large[i] / err_fp_large[i+1])
    print(f"  n={ne_quad_l[i]:d}->{ne_quad_l[i+1]:d}:  "
          f"二次={rate_q:.2f}  线性={rate_l:.2f}  FullParam={rate_f:.2f}")

print(f"\n小变形 (Table 1):")
for i in range(len(ne_lin) - 1):
    rate_l = np.log2(err_lin_small[i] / err_lin_small[i+1])
    print(f"  n={ne_lin[i]:d}->{ne_lin[i+1]:d}:  线性={rate_l:.2f}")

print("\n预期: 二次ANCF ~ O(n^4), 线性/FullParam ANCF ~ O(n^2)")
