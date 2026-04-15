%% main_eigenfrequency.m
%  Nachbagauer (2011) 简支梁特征频率分析 (Sect. 5.2, Table 5)
%  二次ANCF单元, RSVQ应变能, 一致质量矩阵
%  广义特征值: K*phi = omega^2 * M * phi

clear; clc;

% === 材料参数 (Table 5, 与悬臂梁不同!) ===
L_beam = 2.0;  H = 0.4;  W = 0.4;
A_sec  = H * W;
Iz     = W * H^3 / 12;
E_mod  = 1e9;
nu_val = 0.3;
G_mod  = E_mod / (2 * (1 + nu_val));
ks     = 10 * (1 + nu_val) / (12 + 11 * nu_val);
rho    = 7850.0;

% 宏观参数
EA_val   = E_mod * A_sec;
ksGA_val = ks * G_mod * A_sec;
EI_val   = E_mod * Iz;
rhoA_val = rho * A_sec;
rhoI_val = rho * Iz;

sep = repmat('=', 1, 66);
fprintf('%s\n', repmat('=', 1, 66));
fprintf('  Simply-supported beam eigenfrequency (Sect. 5.2, Table 5)\n');
fprintf('  L=%.1f, H=%.1f, W=%.1f, rho=%.0f, E=%.0e, nu=%.1f\n', ...
        L_beam, H, W, rho, E_mod, nu_val);
fprintf('  A=%.2f, Iz=%.6e, ks=%.4f\n', A_sec, Iz, ks);
fprintf('%s\n', repmat('=', 1, 66));

% Euler-Bernoulli 解析参考
omega_eb1 = (pi/L_beam)^2 * sqrt(E_mod*Iz / (rho*A_sec));
omega_ax1 = pi/L_beam * sqrt(E_mod / rho);
fprintf('\n  Euler-Bernoulli analytical reference:\n');
fprintf('    1st bending:  omega = %.3f rad/s\n', omega_eb1);
fprintf('    1st axial:    omega = %.3f rad/s\n', omega_ax1);

% Table 5 reference (1 quadratic element)
ref_bend1  = 105.148;
ref_axial1 = 281.373;
fprintf('\n  Paper Table 5 reference (1 quadratic elem):\n');
fprintf('    1st bending:  %.3f rad/s\n', ref_bend1);
fprintf('    1st axial:    %.3f rad/s\n', ref_axial1);

%% === 收敛研究 ===
ne_list = [1, 2, 4];

all_omega = cell(length(ne_list), 1);
all_evecs = cell(length(ne_list), 1);
all_free  = cell(length(ne_list), 1);

for ni = 1:length(ne_list)
    ne = ne_list(ni);
    nn = 2*ne + 1;
    Le = L_beam / ne;

    fprintf('\n  ne = %d:\n', ne);
    tic;

    % 刚度矩阵 (全DOF)
    K_full = ancf_stiffness_matrix(ne, Le, nn, EA_val, ksGA_val, EI_val);

    % 质量矩阵 (全DOF)
    M_full = ancf_mass_matrix(ne, Le, nn, rhoA_val, rhoI_val);

    % 简支BC: 左端 ux=0,uy=0 (DOF 1,2), 右端 uy=0 (DOF (nn-1)*4+2)
    constrained = [1, 2, (nn-1)*4 + 2];
    all_dofs = 1:(nn*4);
    free = setdiff(all_dofs, constrained);

    K_red = K_full(free, free);
    M_red = M_full(free, free);

    % 广义特征值: K*phi = lambda*M*phi, lambda = omega^2
    [V, D] = eig(K_red, M_red);
    eigvals = diag(D);

    % 只取正特征值
    pos = eigvals > 1e-6;
    eigvals = eigvals(pos);
    V = V(:, pos);

    % 排序
    [eigvals, sort_idx] = sort(eigvals);
    V = V(:, sort_idx);

    omega = sqrt(eigvals);
    dt = toc;

    all_omega{ni} = omega;
    all_evecs{ni} = V;
    all_free{ni}  = free;

    fprintf('    (time %.1fs, %d positive eigenfrequencies)\n', dt, length(omega));
    n_show = min(12, length(omega));
    fprintf('    %4s  %14s  %10s  %8s\n', '#', 'omega (rad/s)', 'f (Hz)', 'Type');
    fprintf('    %s\n', repmat('-', 1, 46));
    for i = 1:n_show
        mode_type = classify_mode(V(:, i), free, nn);
        fprintf('    %4d  %14.3f  %10.3f  %8s\n', i, omega(i), omega(i)/(2*pi), mode_type);
    end
end

%% === 绘图: 频率谱 ===
fig = figure('Position', [100 100 900 550]);
colors_plot = {'b', [0.85 0.33 0.1], [0.8 0 0]};
for ni = 1:length(ne_list)
    ne = ne_list(ni);
    nn = 2*ne + 1;
    omega = all_omega{ni};
    n_show = min(10, length(omega));
    modes = 1:n_show;
    scatter(modes, omega(1:n_show), 80, colors_plot{ni}, 'filled', ...
            'DisplayName', sprintf('%d elem (%d nodes)', ne, nn));
    hold on;
end

% 参考线
yline(ref_bend1, '--', 'Color', [0.5 0.5 0.5], 'LineWidth', 1);
text(0.3, ref_bend1*1.06, sprintf('Table 5 bend1=%.3f', ref_bend1), ...
     'FontSize', 9, 'Color', [0.5 0.5 0.5]);
yline(ref_axial1, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1);
text(0.3, ref_axial1*1.06, sprintf('Table 5 axial1=%.3f', ref_axial1), ...
     'FontSize', 9, 'Color', [0.5 0.5 0.5]);

xlabel('Mode number', 'FontSize', 13);
ylabel('Eigenfrequency \omega (rad/s)', 'FontSize', 13);
title(sprintf('Simply-supported beam eigenfrequency spectrum\n(Nachbagauer 2011, Table 5, Quadratic ANCF + RSVQ)'), ...
      'FontSize', 13);
legend('Location', 'best', 'FontSize', 11);
grid on;

saveas(fig, fullfile(fileparts(mfilename('fullpath')), 'eigenfrequency_spectrum.png'));
fprintf('\n  -> eigenfrequency_spectrum.png saved\n');
fprintf('%s\n', repmat('=', 1, 66));
fprintf('\nStage 3 eigenfrequency complete\n');


%% === 模态分类辅助函数 ===
function mode_type = classify_mode(eigvec, free_dofs, nn)
    full_vec = zeros(nn * 4, 1);
    full_vec(free_dofs) = eigvec;

    A_sec_loc = 0.4 * 0.4;
    Iz_loc    = 0.4 * 0.4^3 / 12;

    ux_e = 0; uy_e = 0; sxe = 0; sye = 0;
    for n = 1:nn
        ux_e = ux_e + A_sec_loc * full_vec((n-1)*4+1)^2;
        uy_e = uy_e + A_sec_loc * full_vec((n-1)*4+2)^2;
        sxe  = sxe  + Iz_loc   * full_vec((n-1)*4+3)^2;
        sye  = sye  + Iz_loc   * full_vec((n-1)*4+4)^2;
    end

    total = ux_e + uy_e + sxe + sye;
    if total < 1e-30
        mode_type = 'zero';
        return;
    end

    bend_frac  = (uy_e + sxe) / total;
    axial_frac = ux_e / total;
    thick_frac = sye / total;

    if bend_frac > 0.5
        mode_type = 'bending';
    elseif axial_frac > 0.4
        mode_type = 'axial';
    elseif thick_frac > 0.4
        mode_type = 'thickness';
    else
        mode_type = 'mixed';
    end
end
