"""
ANCF 柔性摆动画 GIF 生成器 (增强版)
====================================
生成可直接插入PPT的动画GIF:
  - 梁截面填充 (半透明蓝色) + 截面旋转线
  - 末端轨迹追踪 (最近30帧渐变色尾迹)
  - 实时能量横条 (动能/应变能/势能)
  - 时间计数器 (等宽字体, 白底圆角框)
  - 固支端阴影 + 重力箭头
  - 参考构型灰色虚线

依赖: pip install pillow  (Anaconda自带)
输出: pendulum_animation.gif, pendulum_keyframes.png

技术: 2个二次ANCF单元, RSVQ应变能, RK4时间积分
参考: Nachbagauer (2011) + Gerstmayr & Shabana (2006)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os, time as tm

# ═══════════════════════════════════════════════════
# 材料参数 (软梁, 大变形效果)
# ═══════════════════════════════════════════════════
L = 2.0; H = 0.4; W = 0.4; Av = H * W; Iz = W * H**3 / 12
Ev = 2e7; nu = 0.3; Gv = Ev / (2 * (1 + nu)); ks = 10 * (1 + nu) / (12 + 11 * nu)
rho = 7850.0; g_acc = 9.81
NE = 2; Le = L / NE

GP = np.array([-1 / np.sqrt(3), 1 / np.sqrt(3)]); GW = np.array([1.0, 1.0])
LP = np.array([-1.0, 0.0, 1.0]); LW = np.array([1 / 3, 4 / 3, 1 / 3])

# ═══════════════════════════════════════════════════
# RSVQ 能量 + 复步微分内力
# ═══════════════════════════════════════════════════
def energy(qa, ne, Le_, nn):
    qg = np.zeros(nn * 4, dtype=qa.dtype); qg[4:] = qa; U = qa.dtype.type(0)
    for e in range(ne):
        idx = [n * 4 + d for n in (2 * e, 2 * e + 1, 2 * e + 2) for d in range(4)]
        qe = qg[idx]
        ux0, uy0, xe0, ye0 = qe[0:4]; ux1, uy1, xe1, ye1 = qe[4:8]; ux2, uy2, xe2, ye2 = qe[8:12]
        for i in range(2):
            xi = GP[i] * Le_ / 2; dJ = Le_ / 2; w = GW[i]
            p0 = -xi / Le_ + 2 * xi**2 / Le_**2; p1 = 1 - 4 * xi**2 / Le_**2; p2 = xi / Le_ + 2 * xi**2 / Le_**2
            d0 = -1 / Le_ + 4 * xi / Le_**2; d1 = -8 * xi / Le_**2; d2 = 1 / Le_ + 4 * xi / Le_**2
            rpx = 1 + d0 * ux0 + d1 * ux1 + d2 * ux2; rpy = d0 * uy0 + d1 * uy1 + d2 * uy2
            rex = p0 * xe0 + p1 * xe1 + p2 * xe2; rey = 1 + p0 * ye0 + p1 * ye1 + p2 * ye2
            rpex = d0 * xe0 + d1 * xe1 + d2 * xe2; rpey = d0 * ye0 + d1 * ye1 + d2 * ye2
            s = rex**2 + rey**2; sn = s**0.5
            G1 = (rey * rpx - rex * rpy) / sn - 1; G2 = (rex * rpx + rey * rpy) / sn
            K = (rex * rpey - rey * rpex) / s
            U += 0.5 * (Ev * Av * G1**2 + ks * Gv * Av * G2**2 + Ev * Iz * K**2) * w * dJ
        for i in range(3):
            xi = LP[i] * Le_ / 2; dJ = Le_ / 2; w = LW[i]
            p0 = -xi / Le_ + 2 * xi**2 / Le_**2; p1 = 1 - 4 * xi**2 / Le_**2; p2 = xi / Le_ + 2 * xi**2 / Le_**2
            rex = p0 * xe0 + p1 * xe1 + p2 * xe2; rey = 1 + p0 * ye0 + p1 * ye1 + p2 * ye2
            Eee = 0.5 * (rex**2 + rey**2 - 1); U += 0.5 * Ev * Av * Eee**2 * w * dJ
    return U


def internal_force(q):
    nd = len(q); f = np.zeros(nd); h = 1e-30; nn = 2 * NE + 1
    for k in range(nd):
        qc = q.astype(complex); qc[k] += 1j * h
        f[k] = energy(qc, NE, Le, nn).imag / h
    return f


# ═══════════════════════════════════════════════════
# 质量矩阵 + 重力
# ═══════════════════════════════════════════════════
def build_system():
    nn = 2 * NE + 1
    gp3 = np.array([-np.sqrt(3 / 5), 0, np.sqrt(3 / 5)]); gw3 = np.array([5 / 9, 8 / 9, 5 / 9])
    M = np.zeros((nn * 4, nn * 4)); Fg = np.zeros(nn * 4)
    for e in range(NE):
        nodes = [2 * e, 2 * e + 1, 2 * e + 2]
        for ig in range(3):
            xi = gp3[ig] * Le / 2; wt = gw3[ig] * Le / 2
            p = np.array([-xi / Le + 2 * xi**2 / Le**2, 1 - 4 * xi**2 / Le**2, xi / Le + 2 * xi**2 / Le**2])
            for k in range(3):
                for m in range(3):
                    pm = p[k] * p[m] * wt; nk, nm = nodes[k], nodes[m]
                    M[nk * 4, nm * 4] += rho * Av * pm; M[nk * 4 + 1, nm * 4 + 1] += rho * Av * pm
                    M[nk * 4 + 2, nm * 4 + 2] += rho * Iz * pm; M[nk * 4 + 3, nm * 4 + 3] += rho * Iz * pm
                Fg[nodes[k] * 4 + 1] += -rho * g_acc * Av * p[k] * wt
    free = list(range(4, nn * 4))
    return np.linalg.inv(M[np.ix_(free, free)]), Fg[free]


# ═══════════════════════════════════════════════════
# 几何重建 (含截面上下边界)
# ═══════════════════════════════════════════════════
def reconstruct_full(qa, npts=25):
    nn = 2 * NE + 1; qg = np.zeros(nn * 4); qg[4:] = qa
    cl, up, lo = [], [], []
    for e in range(NE):
        idx = [n * 4 + d for n in (2 * e, 2 * e + 1, 2 * e + 2) for d in range(4)]; qe = qg[idx]
        for xi_v in np.linspace(-Le / 2, Le / 2, npts, endpoint=(e == NE - 1)):
            p0 = -xi_v / Le + 2 * xi_v**2 / Le**2; p1 = 1 - 4 * xi_v**2 / Le**2; p2 = xi_v / Le + 2 * xi_v**2 / Le**2
            x0 = (e + 0.5) * Le + xi_v
            xd = x0 + p0 * qe[0] + p1 * qe[4] + p2 * qe[8]
            yd = p0 * qe[1] + p1 * qe[5] + p2 * qe[9]
            rx = p0 * qe[2] + p1 * qe[6] + p2 * qe[10]; ry = 1 + p0 * qe[3] + p1 * qe[7] + p2 * qe[11]
            rn = (rx**2 + ry**2)**0.5; s = H / 2
            cl.append([xd, yd])
            up.append([xd + s * rx / rn, yd + s * ry / rn])
            lo.append([xd - s * rx / rn, yd - s * ry / rn])
    return np.array(cl), np.array(up), np.array(lo)


# ═══════════════════════════════════════════════════
# 仿真 + 帧收集
# ═══════════════════════════════════════════════════
def simulate_collect_frames(T_end=1.5, dt=2e-4, fps=20):
    nn = 2 * NE + 1; nd = (nn - 1) * 4
    Minv, Fg = build_system()
    M_mat = np.linalg.inv(Minv)
    Minv_Fg = Minv @ Fg

    def accel(q):
        return Minv_Fg - Minv @ internal_force(q)

    q = np.zeros(nd); v = np.zeros(nd)
    n_steps = int(T_end / dt)
    frame_every = max(1, int(1 / (fps * dt)))

    frames = []
    tip_trail_x = [L]; tip_trail_y = [0.0]

    cl0, up0, lo0 = reconstruct_full(q)
    frames.append((0.0, q.copy(), v.copy(), cl0, up0, lo0,
                    np.array(tip_trail_x), np.array(tip_trail_y),
                    0.0, 0.0, 0.0))

    print(f"  仿真: T={T_end}s, dt={dt}, {n_steps} steps, {fps} fps")
    t0 = tm.time()

    for step in range(1, n_steps + 1):
        k1v = accel(q);     k1q = v
        k2v = accel(q + 0.5 * dt * k1q); k2q = v + 0.5 * dt * k1v
        k3v = accel(q + 0.5 * dt * k2q); k3q = v + 0.5 * dt * k2v
        k4v = accel(q + dt * k3q);       k4q = v + dt * k3v
        q = q + dt / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
        v = v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)

        if step % frame_every == 0:
            t_cur = step * dt
            cl, up, lo = reconstruct_full(q)
            tip = cl[-1]
            tip_trail_x.append(tip[0]); tip_trail_y.append(tip[1])

            E_kin = 0.5 * v @ M_mat @ v
            E_str = float(energy(q, NE, Le, nn))
            E_grav = -Fg @ q

            frames.append((t_cur, q.copy(), v.copy(), cl.copy(), up.copy(), lo.copy(),
                           np.array(tip_trail_x), np.array(tip_trail_y),
                           E_kin, E_str, E_grav))

            if step % (frame_every * 10) == 0:
                print(f"    t={t_cur:.3f}s  tip=({tip[0]:.3f},{tip[1]:.3f})  [{tm.time() - t0:.1f}s]")

    print(f"  仿真完成! {len(frames)} 帧, {tm.time() - t0:.1f}s")
    return frames


# ═══════════════════════════════════════════════════
# 渲染单帧 (共用逻辑)
# ═══════════════════════════════════════════════════
def render_frame(ax, frame, y_min, y_max, E_max, trail_window=30):
    """在给定 ax 上绘制一帧的所有元素."""
    t_cur, q, v_vec, cl, up, lo, trail_x, trail_y, E_kin, E_str, E_grav = frame

    # --- 参考构型 (灰色虚线) ---
    ax.plot([0, L], [H / 2, H / 2], '--', color='gray', lw=0.8, alpha=0.35)
    ax.plot([0, L], [-H / 2, -H / 2], '--', color='gray', lw=0.8, alpha=0.35)
    ax.plot([0, L], [0, 0], ':', color='gray', lw=0.5, alpha=0.25)

    # --- 末端轨迹尾迹 (最近 trail_window 帧, 渐变透明度) ---
    n_trail = len(trail_x)
    if n_trail > 1:
        i_start = max(0, n_trail - trail_window)
        seg_count = n_trail - i_start - 1
        for j in range(i_start, n_trail - 1):
            frac = (j - i_start) / max(seg_count, 1)
            alpha_t = 0.05 + 0.7 * frac
            ax.plot(trail_x[j:j + 2], trail_y[j:j + 2],
                    '-', color='#FF6B35', alpha=alpha_t, lw=1.5)

    # --- 变形梁: 填充截面 (半透明蓝色) ---
    ax.fill(np.r_[up[:, 0], lo[::-1, 0]], np.r_[up[:, 1], lo[::-1, 1]],
            color='#4A90D9', alpha=0.30)
    # 上下边界线
    ax.plot(up[:, 0], up[:, 1], '-', color='#2C5F9E', lw=2.0)
    ax.plot(lo[:, 0], lo[:, 1], '-', color='#2C5F9E', lw=2.0)
    # 中心线
    ax.plot(cl[:, 0], cl[:, 1], '--', color='#2C5F9E', lw=0.7, alpha=0.4)
    # 端面封口
    ax.plot([up[0, 0], lo[0, 0]], [up[0, 1], lo[0, 1]], '-', color='#2C5F9E', lw=2.0)
    ax.plot([up[-1, 0], lo[-1, 0]], [up[-1, 1], lo[-1, 1]], '-', color='#2C5F9E', lw=2.0)
    # 截面线 (每隔5个采样点)
    for j in range(0, len(cl), 5):
        ax.plot([lo[j, 0], up[j, 0]], [lo[j, 1], up[j, 1]],
                '-', color='#2C5F9E', lw=0.7, alpha=0.45)

    # --- 末端标记 ---
    tip = cl[-1]
    ax.plot(tip[0], tip[1], 'o', color='#E74C3C', ms=6, zorder=5)

    # --- 固支端阴影 ---
    ax.fill_between([-0.15, 0], [y_min - 0.2] * 2, [y_max + 0.2] * 2,
                    color='#888888', alpha=0.20, zorder=0)
    # 斜线阴影效果 (手动画几条斜线)
    for yh in np.arange(y_min - 0.2, y_max + 0.2, 0.08):
        ax.plot([-0.15, 0], [yh, yh + 0.08], '-', color='#666666', lw=0.5, alpha=0.35)
    ax.plot([0, 0], [y_min - 0.2, y_max + 0.2], 'k-', lw=2.5)

    # --- 重力箭头 + "g" 标注 ---
    arr_x = L + 0.18
    arr_top = y_min + 0.45
    arr_bot = y_min + 0.10
    ax.annotate('', xy=(arr_x, arr_bot), xytext=(arr_x, arr_top),
                arrowprops=dict(arrowstyle='->', color='#C0392B', lw=2.5, mutation_scale=15))
    ax.text(arr_x + 0.08, (arr_top + arr_bot) / 2, '$g$',
            color='#C0392B', fontsize=15, fontweight='bold', va='center')

    # --- 左上角时间显示 (等宽字体, 白底圆角框) ---
    ax.text(0.02, 0.97, f't = {t_cur:.3f} s',
            transform=ax.transAxes, fontsize=16, fontweight='bold',
            va='top', fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#AAAAAA', alpha=0.9, lw=1.2))

    # --- 右下角能量柱状图 (inset axes) ---
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    ax_inset = inset_axes(ax, width="25%", height="18%", loc='lower right',
                          borderpad=1.5)
    energy_names = ['PE', 'SE', 'KE']
    energy_vals = [abs(E_grav), abs(E_str), abs(E_kin)]
    energy_colors = ['#27AE60', '#E67E22', '#3498DB']
    y_pos = np.arange(3)
    # 背景槽
    ax_inset.barh(y_pos, [E_max] * 3, color='#EEEEEE', alpha=0.5, height=0.6)
    # 填充条
    ax_inset.barh(y_pos, energy_vals, color=energy_colors, alpha=0.80, height=0.6)
    ax_inset.set_yticks(y_pos)
    ax_inset.set_yticklabels(energy_names, fontsize=7, fontweight='bold')
    ax_inset.set_xlim(0, E_max)
    ax_inset.set_xticks([])
    ax_inset.set_title('Energy', fontsize=8, fontweight='bold', pad=2)
    ax_inset.patch.set_alpha(0.7)
    for spine in ax_inset.spines.values():
        spine.set_edgecolor('#CCCCCC')
        spine.set_linewidth(0.5)

    # --- 坐标轴 ---
    ax.set_xlim(-0.3, L + 0.55)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('$x$ (m)', fontsize=12)
    ax.set_ylabel('$y$ (m)', fontsize=12)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.15, linestyle='-', lw=0.5)


# ═══════════════════════════════════════════════════
# 渲染动画帧 → GIF
# ═══════════════════════════════════════════════════
def render_gif(frames, output_path, fps=20):
    from PIL import Image
    import io

    pil_frames = []
    n_frames = len(frames)

    print(f"  渲染 {n_frames} 帧...")

    # 确定坐标范围
    all_y = []
    for f in frames:
        all_y.extend(f[3][:, 1])
        all_y.extend(f[4][:, 1])
        all_y.extend(f[5][:, 1])
    y_min = min(all_y) - 0.15
    y_max = max(max(all_y) + 0.15, 0.5)

    # 全局能量最大值 (用于柱状图归一化)
    E_max = max(max(abs(f[8]), abs(f[9]), abs(f[10])) for f in frames)
    E_max = max(E_max, 1e-6) * 1.1

    for i, frame in enumerate(frames):
        fig, ax = plt.subplots(figsize=(10, 7))
        render_frame(ax, frame, y_min, y_max, E_max, trail_window=30)
        ax.set_title('ANCF Flexible Pendulum  (2 Quadratic Elements, RSVQ + RK4)',
                     fontsize=12, pad=10)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
        buf.seek(0)
        pil_frames.append(Image.open(buf).copy())
        buf.close()
        plt.close(fig)

        if (i + 1) % 10 == 0:
            print(f"    帧 {i + 1}/{n_frames}")

    print(f"  写入 GIF: {output_path}")
    duration_ms = int(1000 / fps)
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0
    )

    size_mb = os.path.getsize(output_path) / 1e6
    print(f"  完成! {size_mb:.1f} MB, {n_frames} 帧, {fps} fps")


# ═══════════════════════════════════════════════════
# 关键帧拼图
# ═══════════════════════════════════════════════════
def render_keyframes(frames, output_path):
    n_key = 8
    key_indices = np.linspace(0, len(frames) - 1, n_key, dtype=int)

    # 坐标范围
    all_y = []
    for f in frames:
        all_y.extend(f[3][:, 1])
        all_y.extend(f[4][:, 1])
        all_y.extend(f[5][:, 1])
    y_min = min(all_y) - 0.15
    y_max = max(max(all_y) + 0.15, 0.5)
    E_max = max(max(abs(f[8]), abs(f[9]), abs(f[10])) for f in frames)
    E_max = max(E_max, 1e-6) * 1.1

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.flatten()

    for idx, fi in enumerate(key_indices):
        ax = axes[idx]
        render_frame(ax, frames[fi], y_min, y_max, E_max, trail_window=30)
        if idx < 4:
            ax.set_xlabel('')
        if idx % 4 != 0:
            ax.set_ylabel('')

    fig.suptitle('ANCF Flexible Pendulum — Key Frames\n'
                 '(2 Quadratic Elements, RSVQ, $E$=2×10$^7$ Pa, RK4)',
                 fontsize=14, y=1.01)
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> {output_path}")


# ═══════════════════════════════════════════════════
# 主程序
# ═══════════════════════════════════════════════════
if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 60)
    print("  ANCF 柔性摆动画 GIF 生成器 (增强版)")
    print("=" * 60)

    flex = rho * g_acc * L**3 / (Ev * Iz)
    omega1 = 3.516 * np.sqrt(Ev * Iz / (rho * Av)) / L**2
    print(f"  L={L}m, H={H}m, E={Ev:.0e} Pa, rho={rho}")
    print(f"  Flexibility ratio = {flex:.1f}")
    print(f"  omega_1 ~ {omega1:.1f} rad/s, T ~ {2 * np.pi / omega1:.3f} s")

    T_sim = 1.5
    dt_sim = 2e-4
    anim_fps = 20

    frames = simulate_collect_frames(T_sim, dt_sim, anim_fps)

    # 渲染GIF
    gif_path = os.path.join(out_dir, 'pendulum_animation.gif')
    render_gif(frames, gif_path, anim_fps)

    # 关键帧拼图
    print("\n  生成关键帧拼图...")
    keyframe_path = os.path.join(out_dir, 'pendulum_keyframes.png')
    render_keyframes(frames, keyframe_path)

    print("\n" + "=" * 60)
    print(f"  输出文件:")
    print(f"    {gif_path}  (动画, 可直接插入PPT)")
    print(f"    {keyframe_path}  (关键帧拼图, PPT备用)")
    print("=" * 60)
