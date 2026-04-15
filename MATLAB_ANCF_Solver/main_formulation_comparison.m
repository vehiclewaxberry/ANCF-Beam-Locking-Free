%% main_formulation_comparison.m
%  Nachbagauer (2011) 三种应变能公式对比 (Table 4 + Fig. 7)
%  Standard CM (Sect.4.1): Poisson锁定
%  Enhanced CM (Sect.4.2): 部分消除锁定
%  RSVQ       (Sect.4.3): 无锁定

clear; clc;

% === 材料参数 ===
L = 2.0;  H = 0.5;  W = 0.1;
E_mod = 2.07e11;  nu_val = 0.3;
Fs = 5e5 * H^3;       % 小变形载荷
ref_uy = 8.0990325e-4; % MAPLE 参考

sep = repmat('=', 1, 68);
fprintf('%s\n', repmat('=', 1, 68));
fprintf('  三种应变能公式对比 (Table 4, Fig. 7)\n');
fprintf('  小变形 F = %.2e N, MAPLE ref = %.7e\n', Fs, ref_uy);
fprintf('%s\n', repmat('=', 1, 68));

ne_list = [1, 2, 4];
formulations = {'RSVQ', 'Standard CM', 'Enhanced CM'};
energy_funcs = {@ancf_energy_rsvq_quad, @ancf_energy_standard_cm, @ancf_energy_enhanced_cm};
colors = {'b', 'r', [0 0.6 0]};

results_uy = zeros(length(formulations), length(ne_list));

for fi = 1:length(formulations)
    name = formulations{fi};
    efunc = energy_funcs{fi};
    for ni = 1:length(ne_list)
        ne = ne_list(ni);
        nn = 2*ne + 1;
        Le = L / ne;
        nd = (nn - 1) * 4;

        tic;
        q = solve_linear_general(efunc, ne, nn, Le, nd, Fs);
        dt = toc;

        uy = q(end-2);
        err_rel = abs(uy - ref_uy) / ref_uy;
        results_uy(fi, ni) = uy;
        fprintf('  %-14s ne=%d: uy=%.8e  err=%.2e  (%.1fs)\n', ...
                name, ne, uy, err_rel, dt);
    end
    fprintf('\n');
end

%% === 绘图 ===
fig = figure('Position', [100 100 1200 500]);

% 左图: 小变形收敛
ax1 = subplot(1, 2, 1);
ne_arr = ne_list;
for fi = 1:length(formulations)
    err_arr = abs(results_uy(fi,:) - ref_uy) / ref_uy;
    err_arr(err_arr < 1e-15) = 1e-15;
    loglog(ne_arr, err_arr, 'o-', 'Color', colors{fi}, ...
           'MarkerSize', 8, 'LineWidth', 2, 'DisplayName', formulations{fi});
    hold on;
end
h4 = loglog(ne_arr, 0.03*(ne_arr(1)./ne_arr).^4, 'k-', ...
       'LineWidth', 1.5, 'DisplayName', 'O(n^{-4})');
h4.Color(4) = 0.2;
h2 = loglog(ne_arr, 0.03*(ne_arr(1)./ne_arr).^2, 'k--', ...
       'LineWidth', 1.5, 'DisplayName', 'O(n^{-2})');
h2.Color(4) = 0.2;
xlabel('Number of elements', 'FontSize', 13);
ylabel('Relative error', 'FontSize', 13);
title(sprintf('Small deformation convergence\nF = 5x10^5 H^3 N'), 'FontSize', 12);
legend('Location', 'best', 'FontSize', 10);
grid on;
set(gca, 'XTick', ne_arr);

% 右图: 论文 Table 4 大变形数据 (2000 linear elements)
ax2 = subplot(1, 2, 2);
table4_names = {'Standard CM', 'Enhanced CM', 'RSVQ', 'MAPLE'};
table4_uy = [0.6626850, 0.7152418, 0.7105683, 0.71056859];
table4_clr = [1 0.3 0.3; 0.3 0.7 0.3; 0.3 0.3 1; 0.6 0.6 0.6];
bh = bar(1:4, table4_uy, 0.6);
try
    bh.FaceColor = 'flat';
    bh.CData = table4_clr;
catch
    bh.FaceColor = [0.4 0.4 0.8];
end
hold on;
plot(xlim, [0.71056859 0.71056859], '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1);
for i = 1:4
    text(i, table4_uy(i)+0.005, sprintf('%.4f', table4_uy(i)), ...
         'HorizontalAlignment', 'center', 'FontSize', 10);
end
set(gca, 'XTickLabel', table4_names);
ylabel('Tip deflection u_y (m)', 'FontSize', 13);
title(sprintf('Large deformation (Table 4)\nF = 5x10^8 H^3, 2000 linear elements'), 'FontSize', 12);
ylim([0.62 0.73]);
grid on;

sgtitle('Nachbagauer (2011) Poisson locking: Three formulations', 'FontSize', 14);

saveas(fig, fullfile(fileparts(mfilename('fullpath')), 'formulation_comparison.png'));
fprintf('  -> formulation_comparison.png saved\n');

%% === 论文 Table 4 参考 ===
fprintf('\n  论文 Table 4 大变形 (2000 linear elem, F=5e8*H^3):\n');
fprintf('    Standard CM: uy = 0.6627 (Poisson锁定, 偏低 6.7%%)\n');
fprintf('    Enhanced CM: uy = 0.7152 (偏高 0.66%%)\n');
fprintf('    RSVQ:        uy = 0.7106 (正确)\n');
fprintf('    MAPLE:       uy = 0.7106\n');
fprintf('%s\n', repmat('=', 1, 68));
fprintf('\n阶段2 - 公式对比完成\n');


%% === 辅助函数: 线性化求解 ===
function q = solve_linear_general(efunc, ne, nn, Le, nd, F_load)
    q0 = zeros(nd, 1);
    eps_val = 1e-7;
    g0 = ancf_gradient_cs_general(efunc, q0, ne, Le, nn, F_load);
    Km = zeros(nd, nd);
    for j = 1:nd
        ej = zeros(nd, 1);
        ej(j) = eps_val;
        gp = ancf_gradient_cs_general(efunc, q0 + ej, ne, Le, nn, F_load);
        Km(:, j) = (gp - g0) / eps_val;
    end
    Km = 0.5 * (Km + Km');
    q = Km \ (-g0);
end
