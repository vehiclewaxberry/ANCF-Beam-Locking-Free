%% main_convergence_plot.m
%  Nachbagauer (2011) 收敛曲线 (Fig. 6)
%  线性 vs 二次 ANCF 单元收敛性对比
%  数据来源: 论文 Table 1 (小变形) 和 Table 3 (大变形)

clear; clc;

% ============================================================
% 论文数据: Table 1 (小变形, F = 5e5*H^3)
% MAPLE ref: uy = 8.0990325e-4
% ============================================================
ref_uy_small = 8.0990325e-4;

% Quadratic ANCF (Table 1)
ne_quad = [1, 2, 4, 8];
uy_quad_small = [8.09903209e-4, 8.09903250e-4, 8.09903250e-4, 8.09903250e-4];

% Linear ANCF (Table 1)
ne_lin = [1, 2, 4, 8];
uy_lin_small = [7.85067873e-4, 8.03652520e-4, 8.08118143e-4, 8.09457148e-4];

% Fully parameterized ANCF (Table 1)
ne_fp = [1, 2, 4, 8];
uy_fp_small = [7.85067873e-4, 8.03652520e-4, 8.08118143e-4, 8.09457148e-4];

err_quad_small = abs(uy_quad_small - ref_uy_small) / ref_uy_small;
err_lin_small  = abs(uy_lin_small  - ref_uy_small) / ref_uy_small;
err_fp_small   = abs(uy_fp_small   - ref_uy_small) / ref_uy_small;

err_quad_small(err_quad_small < 1e-15) = 1e-15;
err_lin_small(err_lin_small < 1e-15)   = 1e-15;
err_fp_small(err_fp_small < 1e-15)     = 1e-15;

% ============================================================
% 论文数据: Table 3 (大变形, F = 5e8*H^3)
% MAPLE ref: uy = 0.71056859
% ============================================================
ref_uy_large = 0.71056859;

% Quadratic ANCF (Table 3)
ne_quad_l = [1, 2, 4, 8];
uy_quad_large = [6.87752420e-1, 7.08337130e-1, 7.10409100e-1, 7.10558560e-1];

% Linear ANCF (Table 3)
ne_lin_l = [1, 2, 4, 8];
uy_lin_large = [5.18792680e-1, 6.56999260e-1, 6.97645590e-1, 7.07321710e-1];

% Fully parameterized ANCF (Table 3)
ne_fp_l = [1, 2, 4, 8];
uy_fp_large = [5.18807830e-1, 6.56996660e-1, 6.97645050e-1, 7.07321690e-1];

err_quad_large = abs(uy_quad_large - ref_uy_large) / ref_uy_large;
err_lin_large  = abs(uy_lin_large  - ref_uy_large) / ref_uy_large;
err_fp_large   = abs(uy_fp_large   - ref_uy_large) / ref_uy_large;

% 参考斜率
ne_ref = [1, 2, 4, 8];
slope4_ref = err_quad_large(1) * (ne_ref(1) ./ ne_ref) .^ 4;
slope2_ref = err_lin_large(1)  * (ne_ref(1) ./ ne_ref) .^ 2;

% ============================================================
% 绘图
% ============================================================
fig = figure('Position', [100 100 1200 500]);

% --- 子图1: 小变形 (Table 1) ---
subplot(1, 2, 1);
loglog(ne_quad, err_quad_small, 'ro-', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Quadratic ANCF');
hold on;
loglog(ne_lin, err_lin_small, 'bs--', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Linear ANCF');
loglog(ne_fp, err_fp_small, 'g^-.', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Fully param. ANCF');

ne_slope = [1, 8];
s2_base = err_lin_small(1);
hs = loglog(ne_slope, s2_base * (ne_slope(1)./ne_slope).^2, 'k--', ...
       'LineWidth', 1.5, 'DisplayName', 'O(n^{-2})');
hs.Color(4) = 0.3;

xlabel('Number of elements n', 'FontSize', 13);
ylabel('Relative error', 'FontSize', 13);
title(sprintf('Small deformation (Table 1)\nF = 5x10^5 H^3 N'), 'FontSize', 13);
legend('Location', 'best', 'FontSize', 10);
grid on;
set(gca, 'XTick', ne_ref, 'XTickLabel', arrayfun(@num2str, ne_ref, 'UniformOutput', false));

% --- 子图2: 大变形 (Table 3) ---
subplot(1, 2, 2);
loglog(ne_quad_l, err_quad_large, 'ro-', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Quadratic ANCF');
hold on;
loglog(ne_lin_l, err_lin_large, 'bs--', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Linear ANCF');
loglog(ne_fp_l, err_fp_large, 'g^-.', 'MarkerSize', 8, 'LineWidth', 2, ...
       'DisplayName', 'Fully param. ANCF');
h4l = loglog(ne_ref, slope4_ref, 'k-', 'LineWidth', 1.5, ...
       'DisplayName', 'O(n^{-4})');
h4l.Color(4) = 0.3;
h2l = loglog(ne_ref, slope2_ref, 'k--', 'LineWidth', 1.5, ...
       'DisplayName', 'O(n^{-2})');
h2l.Color(4) = 0.3;

xlabel('Number of elements n', 'FontSize', 13);
ylabel('Relative error', 'FontSize', 13);
title(sprintf('Large deformation (Table 3)\nF = 5x10^8 H^3 N'), 'FontSize', 13);
legend('Location', 'best', 'FontSize', 10);
grid on;
set(gca, 'XTick', ne_ref, 'XTickLabel', arrayfun(@num2str, ne_ref, 'UniformOutput', false));

sgtitle('Nachbagauer (2011) ANCF Beam Convergence (Fig. 6)', 'FontSize', 15);

saveas(fig, fullfile(fileparts(mfilename('fullpath')), 'convergence_linear_vs_quadratic.png'));
fprintf('  -> convergence_linear_vs_quadratic.png saved\n');

% ============================================================
% 收敛率
% ============================================================
fprintf('\nConvergence rates (log2(err_n / err_2n)):\n');
fprintf('\nLarge deformation (Table 3):\n');
for i = 1:length(ne_quad_l)-1
    rate_q = log2(err_quad_large(i) / err_quad_large(i+1));
    rate_l = log2(err_lin_large(i)  / err_lin_large(i+1));
    rate_f = log2(err_fp_large(i)   / err_fp_large(i+1));
    fprintf('  n=%d->%d:  Quadratic=%.2f  Linear=%.2f  FullParam=%.2f\n', ...
            ne_quad_l(i), ne_quad_l(i+1), rate_q, rate_l, rate_f);
end

fprintf('\nSmall deformation (Table 1):\n');
for i = 1:length(ne_lin)-1
    rate_l = log2(err_lin_small(i) / err_lin_small(i+1));
    fprintf('  n=%d->%d:  Linear=%.2f\n', ne_lin(i), ne_lin(i+1), rate_l);
end

fprintf('\nExpected: Quadratic ANCF ~ O(n^{-4}), Linear/FullParam ~ O(n^{-2})\n');
fprintf('\n阶段2 - 收敛图完成\n');
