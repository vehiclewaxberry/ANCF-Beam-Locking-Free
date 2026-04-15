%% main_cantilever.m
%  Nachbagauer et al. (2011) 悬臂梁复现
%  二次ANCF单元 + RSVQ 应变能
%  缩减积分: 2-pt Gauss (RSVQ) + 3-pt Lobatto (厚度)
%  梯度方法: 复步微分 (complex-step)

clear; clc;

% === 材料与几何参数 (Sect. 5.1) ===
L  = 2.0;       % 梁长 (m)
H  = 0.5;       % 梁高 (m)
W  = 0.1;       % 梁宽 (m)
A  = H * W;
Iz = W * H^3 / 12.0;
E  = 2.07e11;
nu = 0.3;
G  = E / (2.0 * (1.0 + nu));
ks = 10.0*(1.0+nu) / (12.0+11.0*nu);

sep = repmat('=', 1, 74);
fprintf('%s\n', repmat('=', 1, 74));
fprintf('  Nachbagauer (2011) 悬臂梁复现 -- 二次ANCF + RSVQ\n');
fprintf('  缩减积分: 2-pt Gauss (RSVQ) + 3-pt Lobatto (厚度)\n');
fprintf('  梯度方法: 复步微分 (complex-step, 机器精度)\n');
fprintf('%s\n', repmat('=', 1, 74));
fprintf('  L = %.1f m,  H = %.1f m,  W = %.1f m\n', L, H, W);
fprintf('  E = %.2e Pa,  nu = %.1f,  G = %.2e Pa,  ks = %.6f\n', E, nu, G, ks);

timoshenko = @(F) F*L^3/(3*E*Iz) + F*L/(ks*G*A);

%% ========== Table 1: 小变形  F = 5e5 * H^3 ==========
Fs = 5e5 * H^3;
ref_ux1 = 1.86982122e-7;
ref_uy_maple = 8.0990325e-4;

fprintf('\n  Table 1: 小变形  F = %.4e N\n', Fs);
fprintf('  Timoshenko精确解:  uy = %.8e\n', timoshenko(Fs));
fprintf('  MAPLE参考值:       uy = %.8e\n', ref_uy_maple);
fprintf('\n  %6s  %18s  %18s  %12s\n', '#Elem', 'Displacement ux', 'Displacement uy', 'Abs err uy');
fprintf('  %s\n', repmat('-', 1, 62));

ne_list_s = [1, 2, 4];
for idx = 1:length(ne_list_s)
    ne = ne_list_s(idx);
    tic;
    [q, nit] = ancf_solve_nonlinear(ne, Fs, 1, 1e-12, 50);
    dt = toc;
    ux_val = abs(q(end-3));
    uy_val = q(end-2);
    err = abs(uy_val - ref_uy_maple);
    fprintf('  %6d  %18.8e  %18.8e  %12.4e  (%.1fs, %d iters)\n', ne, ux_val, uy_val, err, dt, nit);
end

fprintf('\n  论文 Table 1 (Quadratic ANCF beam element):\n');
fprintf('       1  1.86982122e-07      8.09903209e-04      4.1e-11\n');
fprintf('  MAPLE   1.88849160e-07      8.09903250e-04\n');

%% ========== Table 3: 大变形  F = 5e8 * H^3 ==========
Fl = 5e8 * H^3;
ref_ux_l = 0.15097114;
ref_uy_l = 0.71056859;

fprintf('\n  Table 3: 大变形  F = %.4e N\n', Fl);
fprintf('  MAPLE参考: ux = %.8f,  uy = %.8f\n', ref_ux_l, ref_uy_l);
fprintf('\n  %6s  %18s  %18s  %12s\n', '#Elem', 'Displacement ux', 'Displacement uy', 'Abs err uy');
fprintf('  %s\n', repmat('-', 1, 62));

ne_list_l = [1, 2, 4];
for idx = 1:length(ne_list_l)
    ne = ne_list_l(idx);
    tic;
    [q, nit] = ancf_solve_nonlinear(ne, Fl, 10, 1e-8, 50);
    dt = toc;
    ux_val = abs(q(end-3));
    uy_val = q(end-2);
    err = abs(uy_val - ref_uy_l);
    fprintf('  %6d  %18.8e  %18.8e  %12.4e  (%.1fs, %d iters)\n', ne, ux_val, uy_val, err, dt, nit);
end

fprintf('\n  论文 Table 3 (Quadratic ANCF beam element):\n');
fprintf('       1  1.39714170e-01      6.87752420e-01      2.2816e-02\n');
fprintf('       2  1.50057210e-01      7.08337130e-01      2.2310e-03\n');
fprintf('       4  1.50909380e-01      7.10409100e-01      1.5900e-04\n');
fprintf('  MAPLE   1.50971140e-01      7.10568590e-01\n');
fprintf('%s\n', repmat('=', 1, 74));

fprintf('\n阶段1完成\n');
