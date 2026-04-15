%% main_integration_comparison.m
%  Nachbagauer (2011) 缩减积分 vs 完全积分 (Fig. 8/9)
%  2-pt Gauss (缩减) vs 3-pt Gauss (完全积分)
%  缩减积分消除剪切锁定, 完全积分导致过刚

clear; clc;

% === 参数 ===
L = 2.0;  H = 0.5;  W = 0.1;
E_mod = 2.07e11;  nu_val = 0.3;
Fs = 5e5 * H^3;
ref_uy = 8.0990325e-4;

% Gauss 积分点
GP2 = [-1/sqrt(3), 1/sqrt(3)];   GW2 = [1.0, 1.0];
GP3 = [-sqrt(3/5), 0, sqrt(3/5)]; GW3 = [5/9, 8/9, 5/9];

ne_list = [1, 2, 4, 8];

sep = repmat('=', 1, 66);
fprintf('%s\n', repmat('=', 1, 66));
fprintf('  RSVQ: 缩减积分 (2-pt) vs 完全积分 (3-pt)\n');
fprintf('  小变形 F = %.2e N, MAPLE ref = %.7e\n', Fs, ref_uy);
fprintf('%s\n', repmat('=', 1, 66));

err_2pt = zeros(1, length(ne_list));
err_3pt = zeros(1, length(ne_list));
uy_2pt  = zeros(1, length(ne_list));
uy_3pt  = zeros(1, length(ne_list));

for ni = 1:length(ne_list)
    ne = ne_list(ni);
    nn = 2*ne + 1;
    Le = L / ne;
    nd = (nn - 1) * 4;

    % 2-pt Gauss (缩减)
    efunc_2pt = @(qa,ne_,Le_,nn_,F_) ancf_energy_rsvq_quad_gauss(qa,ne_,Le_,nn_,F_,GP2,GW2);
    tic;
    q2 = solve_linear_param(efunc_2pt, ne, nn, Le, nd, Fs);
    dt2 = toc;

    % 3-pt Gauss (完全)
    efunc_3pt = @(qa,ne_,Le_,nn_,F_) ancf_energy_rsvq_quad_gauss(qa,ne_,Le_,nn_,F_,GP3,GW3);
    tic;
    q3 = solve_linear_param(efunc_3pt, ne, nn, Le, nd, Fs);
    dt3 = toc;

    uy_2pt(ni) = q2(end-2);
    uy_3pt(ni) = q3(end-2);
    err_2pt(ni) = abs(q2(end-2) - ref_uy) / ref_uy;
    err_3pt(ni) = abs(q3(end-2) - ref_uy) / ref_uy;

    fprintf('  ne=%2d (%2dDOF): 2pt uy=%.8e err=%.2e (%.1fs) | 3pt uy=%.8e err=%.2e (%.1fs)\n', ...
            ne, nd, uy_2pt(ni), err_2pt(ni), dt2, uy_3pt(ni), err_3pt(ni), dt3);
end

%% === 收敛率 ===
fprintf('\n  Convergence rate log2(err_n / err_2n):\n');
for i = 1:length(ne_list)-1
    if err_2pt(i+1) > 1e-16
        r2 = log2(err_2pt(i) / err_2pt(i+1));
    else
        r2 = inf;
    end
    if err_3pt(i+1) > 1e-16
        r3 = log2(err_3pt(i) / err_3pt(i+1));
    else
        r3 = inf;
    end
    fprintf('    ne %d->%d:  2pt=%.2f  3pt=%.2f\n', ne_list(i), ne_list(i+1), r2, r3);
end

%% === 绘图 ===
fig = figure('Position', [100 100 800 550]);
ne_arr = ne_list;

loglog(ne_arr, err_2pt, 'ro-', 'MarkerSize', 9, 'LineWidth', 2.2, ...
       'DisplayName', '2-pt Gauss (reduced)');
hold on;
loglog(ne_arr, err_3pt, 'bs--', 'MarkerSize', 9, 'LineWidth', 2.2, ...
       'DisplayName', '3-pt Gauss (full)');
h4 = loglog(ne_arr, err_2pt(1)*(ne_arr(1)./ne_arr).^4, 'k-', ...
       'LineWidth', 1.5, 'DisplayName', 'O(n^{-4})');
h4.Color(4) = 0.25;
h2 = loglog(ne_arr, err_3pt(1)*(ne_arr(1)./ne_arr).^2, 'k--', ...
       'LineWidth', 1.5, 'DisplayName', 'O(n^{-2})');
h2.Color(4) = 0.25;

xlabel('Number of elements', 'FontSize', 13);
ylabel('Relative error', 'FontSize', 13);
title(sprintf('RSVQ: Reduced vs Full integration (shear locking)\nNachbagauer (2011) Fig. 8/9, Quadratic ANCF'), ...
      'FontSize', 13);
legend('Location', 'best', 'FontSize', 11);
grid on;
set(gca, 'XTick', ne_arr);

saveas(fig, fullfile(fileparts(mfilename('fullpath')), 'integration_comparison.png'));
fprintf('\n  -> integration_comparison.png saved\n');
fprintf('%s\n', repmat('=', 1, 66));
fprintf('\n阶段2 - 积分对比完成\n');


%% === 辅助函数 ===
function q = solve_linear_param(efunc, ne, nn, Le, nd, F_load)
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
