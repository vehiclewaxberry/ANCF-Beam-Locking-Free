# 📖 Nachbagauer (2011) ANCF 梁单元论文完整复现

本项目是对以下论文的 **完整数值复现**：

> **Nachbagauer, Pechstein, Irschik & Gerstmayr (2011)**
> "A new locking-free formulation for planar, shear deformable, linear and quadratic beam finite elements based on the Absolute Nodal Coordinate Formulation"
> *Multibody System Dynamics*, 26:245–263, DOI: 10.1007/s11044-011-9249-8

同时建立了与以下论文的理论统一：

> **Auricchio, Carotenuto & Reali (2008)**
> "On the geometrically exact beam model: A consistent, effective and simple derivation from three-dimensional finite-elasticity"
> *Int. J. Solids Struct.*, 45:4766–4781

**一句话总结**：用 Python 从零实现了一种能处理大变形的梁有限元 (ANCF 梁)，复现了论文中全部数值算例（静力、动力、特征频率），所有结果与论文数据精确吻合（8 位有效数字）。

---

## 🎯 这篇论文解决了什么问题？

### 背景：什么是 ANCF？

在工程中，分析 **柔性结构的大变形问题**（如机器人手臂弯曲、卫星天线展开、柔性传动带运动）时，传统小变形梁理论失效。**ANCF（Absolute Nodal Coordinate Formulation，绝对节点坐标法）** 的核心优势：

- **质量矩阵是常数** — 不随变形更新，计算效率高
- **不需要旋转角度** — 用位移梯度代替转角，避免旋转参数的奇异性
- **等参描述** — 几何和位移用相同的形函数插值

### 论文解决的两个关键问题

| 问题 | 说明 | 论文的解决方案 |
|------|------|----------------|
| **Poisson 锁定** | 标准公式中 ν 耦合了轴向和横向应变，导致纯弯曲时产生虚假刚度，位移偏小 6.7% | RSVQ 公式：用三个解耦的广义应变 (Γ₁, Γ₂, K) 代替 Green-Lagrange 应变张量 |
| **收敛阶不足** | 已有的 fully parameterized ANCF 单元虽然自由度多，但收敛阶仅 O(n²) | 二次 ANCF 单元：相同自由度数实现 O(n⁴) 超收敛 |

---

## 🧮 论文公式体系（技术参考）

### 几何描述 (Sect. 2-3) — 形函数与坐标插值

位移场通过形函数插值 (Eq. 9): **r** = **S**(q₀ + q)

| 公式 | 内容 | 说明 |
|------|------|------|
| Eq. 1 | ξ = Lξ₀/2, η = Hη₀/2 | 单位域 → 物理域坐标变换 |
| Eq. 7 | S₁ = (L/2−ξ)/L, S₂ = η·S₁, ... | 线性形函数 (2 节点, 8 DOF) |
| Eq. 11 | S₁ = −2ξ(L/2−ξ)/L², S₅ = −4(ξ−L/2)(ξ+L/2)/L², ... | 二次形函数 (3 节点, 12 DOF) |

### 三种应变能公式 (Sect. 4) — 论文核心对比

**标准 CM (Sect. 4.1)** — 2D Green-Lagrange + 耦合弹性矩阵 D → Poisson 锁定

| 公式 | 表达式 | 对应代码 |
|------|--------|---------|
| Eq. 16 | D = E/(1−ν²) [[1,ν,0],[ν,1,0],[0,0,(1−ν)/2]] | `energy_cm()` |
| Eq. 18 | U_CM = ½∫∫ εᵀDε dξ dη | `energy_cm()` |

**增强 CM (Sect. 4.2)** — D 分裂消除 Poisson 锁定

| 公式 | 表达式 | 对应代码 |
|------|--------|---------|
| Eq. 19–22 | D = D⁰ + Dᵛ, Dᵛ 仅在 η=0 积分 | `energy_ecm()` |

**RSVQ (Sect. 4.3)** — 完全解耦，无任何锁定 (推荐)

| 公式 | 表达式 | 对应代码 |
|------|--------|---------|
| Eq. 26 | K = (r,η × r',η) / \|r,η\|² | `energy()` 中 `K` |
| Eq. 27 | Γ₁ = t₁ᵀr' − 1, Γ₂ = t₂ᵀr' | `energy()` 中 `G1`, `G2` |
| Eq. 28 | t₂ = r,η/\|r,η\|, t₁ = r̂,η/\|r,η\| | 截面方向单位矢量 |
| Eq. 29 | U_RSVQ = ½∫(EA·Γ₁² + ks·GA·Γ₂² + EI·K²) dξ | RSVQ 应变能 |
| Eq. 30 | U_thick = ½∫EA·E_{ηη}² dξ | 厚度应变能 |
| Eq. 31 | U = U_RSVQ + U_thick | 总应变能 |

### 积分方案 (Sect. 5, p.257)

- **RSVQ 项**: 2-pt Gauss (缩减积分, 3 阶精确) — 对 4 阶剪切项的选择性欠积分防止锁定
- **厚度项**: Lobatto 节点积分 (节点处求值)
- **完全积分对比**: 3-pt Gauss (5 阶精确) 导致剪切锁定，收敛阶退化

---

## 🧮 核心数学（简化版）

> 如果你没有力学背景，可以跳过上面的公式体系，从这里开始。

### 节点自由度

每个节点有 4 个自由度：

```
q = [uₓ, u_y, uₓ,η, u_y,η]
      ↑     ↑      ↑        ↑
    x位移  y位移  截面方向x  截面方向y
```

- `uₓ, u_y`：节点的位移（和普通有限元一样）
- `uₓ,η, u_y,η`：截面方向的变化（类似转角，但还能描述截面厚度变形）

### 三种应变能公式对比

| 公式 | 应变定义 | 是否锁定 | 论文章节 |
|------|----------|----------|----------|
| 标准 CM | E = ½(FᵀF−I) + 完整弹性矩阵 D (含 ν 耦合) | ❌ Poisson 锁定 (误差 6.7%) | Sect. 4.1 |
| 增强 CM | D = D₀+Dν，Dν 仅在轴线积分 | ✅ 消除 | Sect. 4.2 |
| **RSVQ** | 三个独立广义应变 Γ₁(轴向), Γ₂(剪切), K(弯曲) | ✅ 消除 | Sect. 4.3 |

### RSVQ 广义应变的直觉 (Eqs. 26–28)

```
Γ₁ = t₁ᵀr' − 1      轴向应变（梁被拉伸了多少）
Γ₂ = t₂ᵀr'           剪切应变（截面偏离垂直多少）
K  = (r,η × r',η)/|r,η|²   弯曲曲率（梁弯了多少）
```

应变能 (Eq. 29) 三项完全解耦，因此无锁定：

```
U_RSVQ = ½∫(EA·Γ₁² + ks·GA·Γ₂² + EI·K²) dξ
           ↑ 轴向     ↑ 剪切       ↑ 弯曲
```

### 为什么缩减积分消除锁定

二次单元的 Γ₂² 在 ξ 方向为 4 阶多项式。2-pt Gauss (精确到 3 阶) 对其欠积分 → 允许零能剪切模式 → 单元更柔 → 无锁定。3-pt Gauss (精确到 5 阶) 精确积分 → 单元过刚 → 锁定。

### 为什么 RSVQ 避免 Poisson 锁定

标准 CM 的弹性矩阵 D 耦合了 E_{ξξ} 和 E_{ηη}，弯曲要求沿厚度方向的 Poisson 收缩，但 ANCF 的截面梯度 DOF 只能表示常数厚度变形 → 矛盾 → 锁定。RSVQ 本构关系完全解耦 (N = EA·Γ₁, Q = ks·GA·Γ₂, M = EI·K)，不含 Poisson 耦合项。

---

## 📁 文件说明

### Python 求解器

| 文件名 | 功能 | 复现内容 | 运行时间 |
|--------|------|----------|----------|
| `ancf_cantilever_python_solver.py` | **二次单元**静力求解器 (Newton-Raphson) | Table 1 & 3 (悬臂梁小/大变形) | ~2 min |
| `ancf_linear_element.py` | **线性单元** + 三种公式 + 稀疏组装 | Table 1 & 3 线性行 + Table 4 | ~30 min |
| `ancf_formulation_comparison.py` | 标准CM / 增强CM / RSVQ 对比 | Table 4, Fig. 7 | ~10 min |
| `ancf_integration_comparison.py` | 缩减积分 vs 完全积分 | Fig. 8 & 9 | ~5 min |
| `ancf_eigenfrequency.py` | 简支梁特征频率 + 模态形状 | Table 5–7, Fig. 10 | ~3 min |
| `ancf_flexible_pendulum.py` | 柔性摆动力学 (Gerstmayr 2006, RK4) | 柔性摆 benchmark | ~10 min |
| `ancf_pendulum_animation.py` | 柔性摆 GIF 动画 | — | ~1 min |

### 辅助脚本

| 文件名 | 功能 |
|--------|------|
| `ancf_symbolic_derivation.py` | SymPy 符号推导：形函数 + RSVQ 应变 + LaTeX 输出 |
| `ancf_convergence_plot.py` | 收敛曲线绘制 (Fig. 6): 线性 O(n²) vs 二次 O(n⁴) |
| `ancf_deformation_plot.py` | 变形构型可视化 (ne=4 单元) |
| `ancf_deformation_plot_ne2.py` | 变形构型可视化 (ne=2 单元) |
| `auricchio_polar_decomposition.py` | Auricchio (2008) 极分解 F=AΛ 可视化与验证 |

### 交互式演示 & 图片

| 文件名 | 内容 |
|--------|------|
| `ancf_interactive_demo.html` | 4 标签页交互演示 (悬臂梁变形 / 9 模态振动 / 公式对比 / 柔性摆) |
| `convergence_linear_vs_quadratic.png` | 线性 O(n²) vs 二次 O(n⁴) 收敛曲线 (Fig. 6) |
| `polar_decomposition_visualization.png` | Auricchio 极分解 5 面板图 |
| `pendulum_gerstmayr_comparison.png` | 柔性摆动力学 (末端轨迹 + 能量守恒) |
| `pendulum_snapshots.png` | 柔性摆变形快照序列 |
| `eigenfrequency_spectrum.png` | 9 模态频谱 + 模态形状 |
| `formulation_comparison.png` | 三种应变能公式收敛对比 |
| `integration_comparison.png` | 缩减积分 vs 完全积分 |

---

## 🚀 环境配置与运行

### 环境要求

- **Python 3.10+**（推荐 Anaconda）
- 依赖包：`numpy`, `scipy`, `matplotlib`, `sympy`

```bash
# conda
conda create -n ancf python=3.13 && conda activate ancf
pip install numpy scipy matplotlib sympy

# 或 pip
pip install numpy scipy matplotlib sympy
```

### 运行脚本

```bash
cd "Example reproduction program"

# 1. 符号推导验证 (~1s)
python ancf_symbolic_derivation.py

# 2. 核心求解器: Table 1 + 3, 二次单元 (~2min)
python ancf_cantilever_python_solver.py

# 3. 线性单元 + 三种公式: Table 1 + 3 + 4 (~30min)
python ancf_linear_element.py

# 4. 缩减积分 vs 完全积分 Fig. 8/9 (~5min)
python ancf_integration_comparison.py

# 5. 三种公式对比 Table 4, Fig. 7 (~10min)
python ancf_formulation_comparison.py

# 6. 特征频率 Table 5 (~3min)
python ancf_eigenfrequency.py

# 7. 柔性摆动力学 (~10min)
python ancf_flexible_pendulum.py

# 8. Auricchio 极分解统一验证 (~5min)
python auricchio_polar_decomposition.py

# 9. 交互演示: 直接在浏览器中打开
start ancf_interactive_demo.html
```

---

## ✅ 数值验证结果汇总

### Table 1 — 小变形悬臂梁 (RSVQ)

载荷 F = 62,500 N，参考解 u_y = 8.0990325×10⁻⁴ m

| 单元类型 | ne=1 | ne=4 | ne=256 |
|----------|------|------|--------|
| 二次 ANCF | **8.09903209e-04** ✅ | 精确 | — |
| 线性 ANCF | 6.16666566e-04 | 7.97825954e-04 | **8.09900305e-04** ✅ |

### Table 3 — 大变形悬臂梁 (RSVQ)

载荷 F = 6.25×10⁷ N，MAPLE 参考 u_y = 0.71056859 m

| 单元类型 | ne=1 | ne=4 | ne=16 |
|----------|------|------|-------|
| 二次 ANCF | 0.68775242 | **0.71040910** ✅ | 精确 |
| 线性 ANCF | 0.54225823 | 0.69593561 | 0.70962389 |

收敛阶：二次 → **O(n⁴)**，线性 → **O(n²)**，与 Table 2 完全一致 ✅

### Table 4 — 三种公式对比 (ne=2000 线性单元)

| 公式 | u_y (m) | 与 MAPLE 差异 | 锁定？ |
|------|---------|--------------|--------|
| Standard CM | 0.6626858 | **−6.7%** | ❌ Poisson 锁定 |
| Enhanced CM | 0.7152426 | +0.66% | ✅ 无 |
| **RSVQ** | **0.7105685** | **0.00003%** | ✅ 无 |

### Table 5 — 特征频率 (1 个二次单元, 简支梁)

| 模态 | 计算值 (rad/s) | 论文值 | 匹配 |
|------|---------------|--------|------|
| 第 1 弯曲 | **105.148** | 105.148 | ✅ |
| 第 1 轴向 | **281.373** | 281.373 | ✅ |

### Auricchio–Nachbagauer 对应关系

| Nachbagauer (ANCF) | Auricchio (极分解) | 最大差异 |
|---------------------|-------------------|----------|
| Γ₁ (轴向应变) | γ₃ʳ (Eq. 34) | 4.44×10⁻¹⁶ |
| Γ₂ (剪切应变) | γ₁ʳ (Eq. 34) | 1.28×10⁻¹⁶ |
| K (弯曲曲率) | ω₂ʳ (Eq. 25) | 0.0 |

### 柔性摆动力学 (Gerstmayr & Shabana 2006)

| 指标 | 结果 |
|------|------|
| 参数 | L=2m, ρA=0.1 kg/m, EA=10000 N, EI=0.5 N·m², ω₀=4 rad/s |
| 能量守恒漂移 | 4.5×10⁻⁶ (RK4, dt=1e-4, T=2s) |

---

## 🐛 复现过程中修复的 4 个关键 Bug

这些 bug 记录了从"看上去对"到"数值精确"的完整调试过程，对理解有限元实现非常有教学价值：

### Bug 1：应变公式错误（物理模型）

```
❌ 错误: Γ₁ = ½(|r'|² − 1)          ← Green-Lagrange 型（标准 CM 思路）
✅ 正确: Γ₁ = t₁ᵀr' − 1             ← RSVQ 型（Eq. 27）
```

**影响**：误差从 12.57% 降至 < 0.001%。使用了错误的应变定义等于实现了"带锁定的标准 CM 公式"。

### Bug 2：曲率计算中的导数对象错误

```
❌ 错误: K 使用 r'' = ∂²r/∂ξ²       ← 轴线的二阶导
✅ 正确: K 使用 r',η = ∂²r/∂ξ∂η     ← 混合偏导（Eq. 26）
```

**影响**：曲率是弯曲应变的核心量，用错导数对象导致弯曲刚度完全错误。

### Bug 3：积分阶次错误（数值方法）

```
❌ 错误: 3-pt Gauss（完全积分, 精确到 5 次多项式）
✅ 正确: 2-pt Gauss（缩减积分, 精确到 3 次多项式）
```

**影响**：完全积分导致剪切锁定，收敛阶从 O(n⁴) 退化为 O(n²)。论文 p.257 "third-order integration rules" 指的是"精确积分 3 次的规则"(2-pt Gauss)，不是 3 点高斯。

### Bug 4：梯度精度不足

```
❌ 错误: scipy.optimize.approx_fprime（精度 ~1e-8）
✅ 正确: 复步微分 f'(x) = Im[f(x+ih)]/h, h=1e-30（精度 ~1e-15）
```

**影响**：Newton-Raphson 收敛精度从 1e-8 提升到 1e-15，使 8 位有效数字验证成为可能。

---

## 🔬 与 Auricchio (2008) 几何精确梁的统一

Nachbagauer 的 RSVQ 应变能在物理上等价于 Simo-Reissner 梁理论的应变能。Auricchio 通过变形梯度的**扩展极分解** F = AΛ 给出了相同应变的另一种推导路径。

**核心对应关系**（2D 平面情形）：
- Λ — 截面刚体旋转（正交张量，从 r,η 提取）
- A = I + a⊗t₃ — 局部拉伸张量
- aʳ = Λᵀa — 参考局部应变向量

两者广义应变的数值差异为机器精度量级 (< 5×10⁻¹⁶)，证明了：

**ANCF 框架 + RSVQ 应变能 ≡ 几何精确梁理论**

ANCF 不仅是一种"绝对坐标技巧"，而是几何精确梁理论在绝对坐标下的自然表达。详见 `auricchio_polar_decomposition.py` 和 `polar_decomposition_visualization.png`。

---

## 📚 参考文献

1. Nachbagauer, Pechstein, Irschik & Gerstmayr (2011). *A new locking-free formulation for planar, shear deformable, linear and quadratic beam finite elements based on ANCF.* Multibody Syst Dyn, 26:245–263.
2. Auricchio, Carotenuto & Reali (2008). *On the geometrically exact beam model.* Int J Solids Struct, 45:4766–4781.
3. Gerstmayr & Shabana (2006). *Analysis of thin beams and cables using ANCF.* Nonlinear Dyn, 45:109–130.
4. Simo & Vu-Quoc (1986). *A three-dimensional finite-strain rod model. Part II.* CMAME, 58:79–116.
5. Gerstmayr, Matikainen & Mikkola (2008). *A geometrically exact beam element based on ANCF.* Multibody Syst Dyn, 20:359–384.
6. Omar & Shabana (2001). *A two-dimensional shear deformable beam for large rotation.* J Sound Vib, 243(3):565–576.
7. Reissner (1972). *On one-dimensional finite-strain beam theory: the plane problem.* J Appl Math Phys, 23:795–804.

---

## 🗂 项目结构

```
连续介质力学_NACF梁-几何精确梁/
├── A_new_locking-free_formulation...pdf   ← Nachbagauer 2011 原文
├── On_the_geometrically_exact...pdf       ← Auricchio 2008 原文
├── Example reproduction program/          ← 所有代码和输出
│   ├── ancf_cantilever_python_solver.py   ← 核心：二次单元求解器
│   ├── ancf_linear_element.py             ← 线性单元 + 三公式
│   ├── ancf_formulation_comparison.py     ← Poisson 锁定演示
│   ├── ancf_integration_comparison.py     ← 积分阶次对比
│   ├── ancf_eigenfrequency.py             ← 特征频率
│   ├── ancf_flexible_pendulum.py          ← 柔性摆动力学
│   ├── ancf_symbolic_derivation.py        ← 符号推导
│   ├── auricchio_polar_decomposition.py   ← 极分解统一验证
│   ├── ancf_interactive_demo.html         ← 交互演示 (4 标签页)
│   ├── *.png                              ← 生成的图片
│   └── README.md                          ← 本文件
```

---

## 💡 给零基础协作者的建议

### 建议阅读顺序

1. **先看交互演示** — 打开 `ancf_interactive_demo.html`，直观感受各个算例
2. **运行核心求解器** — `python ancf_cantilever_python_solver.py`，观察输出与论文数据的对比
3. **理解 Bug 修复过程** — 阅读上面「4 个关键 Bug」部分，这是最有价值的工程经验
4. **看符号推导** — 运行 `ancf_symbolic_derivation.py`，查看形函数和应变的 LaTeX 推导
5. **深入公式对比** — 运行 `ancf_formulation_comparison.py`，直观看到 Poisson 锁定的数值证据

### 核心代码结构（以 `ancf_cantilever_python_solver.py` 为例）

```python
# 1. 材料参数 (Sect. 5.1)
L, H, W = 2.0, 0.5, 0.1       # 梁的几何尺寸 (m)
E, ν = 2.07e11, 0.3            # 弹性模量 (Pa) 和泊松比

# 2. 积分格式
# RSVQ 项: 2-pt Gauss (缩减积分, 消除剪切锁定)
# 厚度项: 3-pt Lobatto (节点积分)

# 3. 能量函数 energy(q)
# 输入: 节点位移向量 q → 在每个积分点上:
#   计算 r' (轴线切向量) 和 r,η (截面方向向量)
#   → 计算 Γ₁, Γ₂, K (RSVQ 广义应变)
#   → 累加应变能 U_RSVQ + U_thickness

# 4. 求解: Newton-Raphson, 复步微分梯度 (h=1e-30), 中心差分 Hessian
```

### 材料参数速查

| 参数 | 悬臂梁 (Sect. 5.1) | 简支梁 (Sect. 5.2) | 柔性摆 (Gerstmayr) |
|------|-------|-------|-------|
| L | 2.0 m | 2.0 m | 2.0 m |
| H × W | 0.5 × 0.1 m | 0.4 × 0.4 m | — |
| E | 2.07e11 Pa | 1e9 Pa | EA=10000 N |
| ρ | — | 7850 kg/m³ | ρA=0.1 kg/m |
| F_small / F_large | 5e5·h³ / 5e8·h³ N | — | — |

### 如果你想扩展本项目

- **3D 扩展**：增加扭转自由度和 SO(3) 旋转
- **隐式时间积分**：刚性问题需要 HHT-α 或 Generalized-α
- **更多 benchmark**：Lee 框架大变形、Williams 开关问题等经典算例

---

*项目创建于 2026 年 4 月 · 连续介质力学课程*
