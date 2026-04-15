%% main_deformation_plot.m
%  Nachbagauer (2011) ANCF 悬臂梁变形构型可视化
%  小变形 / 中等变形 / 大变形, ne=4 二次单元

clear; clc;

% === Parameters ===
L_beam = 2.0;  H = 0.5;  W = 0.1;
ne = 4;

Fs = 5e5 * H^3;    % small deformation
Fm = 5e7 * H^3;    % medium deformation
Fl = 5e8 * H^3;    % large deformation

sep = repmat('=', 1, 64);
fprintf('%s\n', repmat('=', 1, 64));
fprintf('  ANCF Deformation Visualization -- %d quadratic elements\n', ne);
fprintf('%s\n', repmat('=', 1, 64));

%% === Solve ===
fprintf('\n  [1/3] Small deformation F=%.2e N...\n', Fs);
tic;
[qs, ~] = ancf_solve_nonlinear(ne, Fs, 1, 1e-12, 50);
fprintf('    uy = %.6e  (%.1fs)\n', qs(end-2), toc);

fprintf('  [2/3] Medium deformation F=%.2e N...\n', Fm);
tic;
[qm, ~] = ancf_solve_nonlinear(ne, Fm, 5, 1e-8, 50);
fprintf('    uy = %.6f  (%.1fs)\n', qm(end-2), toc);

fprintf('  [3/3] Large deformation F=%.2e N...\n', Fl);
tic;
[ql, ~] = ancf_solve_nonlinear(ne, Fl, 10, 1e-8, 50);
fprintf('    uy = %.6f  (%.1fs)\n', ql(end-2), toc);

%% === Reconstruct geometry ===
[cls, ups, los] = reconstruct_full(qs, ne, L_beam, H);
[clm, upm, lom] = reconstruct_full(qm, ne, L_beam, H);
[cll, upl, lol] = reconstruct_full(ql, ne, L_beam, H);

%% === Plot: deformation comparison ===
fig = figure('Position', [100 100 1300 500]);
ref_rx = [0 L_beam L_beam 0 0];
ref_ry = [-H/2 -H/2 H/2 H/2 -H/2];

% Small deformation
subplot(1, 3, 1);
plot(ref_rx, ref_ry, 'k--', 'LineWidth', 1, 'Color', [0 0 0 0.3]); hold on;
fill(ref_rx(1:4), ref_ry(1:4), [0.8 0.8 0.8], 'FaceAlpha', 0.06, 'EdgeColor', 'none');
draw_beam_filled(gca, cls, ups, los, [0.12 0.47 0.71], 0.3, ...
    sprintf('u_y = %.4e m', qs(end-2)));
fill([-0.06 0 0 -0.06], [-H/2-0.02 -H/2-0.02 H/2+0.02 H/2+0.02], ...
     [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
xlabel('x (m)'); ylabel('y (m)');
title(sprintf('Small: F = %.2e N', Fs), 'FontSize', 11);
axis equal; legend('FontSize', 9); grid on;

% Medium deformation
subplot(1, 3, 2);
plot(ref_rx, ref_ry, 'k--', 'LineWidth', 1, 'Color', [0 0 0 0.3]); hold on;
fill(ref_rx(1:4), ref_ry(1:4), [0.8 0.8 0.8], 'FaceAlpha', 0.06, 'EdgeColor', 'none');
draw_beam_filled(gca, clm, upm, lom, [0.17 0.63 0.17], 0.3, ...
    sprintf('u_y = %.4f m', qm(end-2)));
fill([-0.08 0 0 -0.08], [-H/2-0.05 -H/2-0.05 H/2+0.05 H/2+0.05], ...
     [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
xlabel('x (m)'); ylabel('y (m)');
title(sprintf('Medium: F = %.2e N', Fm), 'FontSize', 11);
axis equal; legend('FontSize', 9); grid on;

% Large deformation
subplot(1, 3, 3);
plot(ref_rx, ref_ry, 'k--', 'LineWidth', 1, 'Color', [0 0 0 0.3]); hold on;
fill(ref_rx(1:4), ref_ry(1:4), [0.8 0.8 0.8], 'FaceAlpha', 0.06, 'EdgeColor', 'none');
draw_beam_filled(gca, cll, upl, lol, [0.84 0.15 0.16], 0.3, ...
    sprintf('u_y = %.4f m', ql(end-2)));
fill([-0.1 0 0 -0.1], [-H/2-0.1 -H/2-0.1 H/2+0.1 H/2+0.1], ...
     [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');
xlabel('x (m)'); ylabel('y (m)');
title(sprintf('Large: F = %.2e N', Fl), 'FontSize', 11);
axis equal; legend('FontSize', 9); grid on;

sgtitle(sprintf('Nachbagauer (2011) ANCF Cantilever Deformation (%d Quadratic Elements, RSVQ)', ne), ...
        'FontSize', 13);

saveas(fig, fullfile(fileparts(mfilename('fullpath')), 'deformation_comparison.png'));
fprintf('\n  -> deformation_comparison.png saved\n');

%% === Plot 2: Progressive loading ===
fig2 = figure('Position', [100 100 900 650]);
F_levels = [1e8, 2e8, 5e8, 1e9, 2e9] * H^3;
cmap = parula(length(F_levels));

plot(ref_rx, ref_ry, 'k--', 'LineWidth', 1.2, 'Color', [0 0 0 0.3]); hold on;
fill(ref_rx(1:4), ref_ry(1:4), [0.8 0.8 0.8], 'FaceAlpha', 0.06, 'EdgeColor', 'none');
fill([-0.12 0 0 -0.12], [-H/2-0.3 -H/2-0.3 H/2+0.3 H/2+0.3], ...
     [0.5 0.5 0.5], 'FaceAlpha', 0.3, 'EdgeColor', 'none');

% Use previous solution as warm start
q_prev = zeros((2*ne+1-1)*4, 1);
F_prev_val = 0;

fprintf('\n  Progressive loading:\n');
for i = 1:length(F_levels)
    F_val = F_levels(i);
    n_sub = max(1, ceil((F_val - F_prev_val) / 2.5e7));
    fprintf('    [%d/%d] F=%.2e N (%d steps)...', i, length(F_levels), F_val, n_sub);

    tic;
    % Incremental solve from previous state
    nn_v = 2*ne+1;
    Le_v = L_beam/ne;
    nd_v = (nn_v-1)*4;
    q_cur = q_prev;
    dF = (F_val - F_prev_val) / n_sub;
    for step = 1:n_sub
        Fc = F_prev_val + dF * step;
        for it = 1:50
            g = ancf_gradient_cs(q_cur, ne, Le_v, nn_v, Fc);
            gn = norm(g);
            if gn < 1e-8, break; end
            Kt = hess_local(q_cur, ne, Le_v, nn_v, Fc);
            q_cur = q_cur - Kt \ g;
        end
    end
    dt = toc;

    [cl_i, up_i, lo_i] = reconstruct_full(q_cur, ne, L_beam, H);
    lbl = sprintf('F=%.1e N (u_y=%.4f)', F_val, q_cur(end-2));
    draw_beam_filled(gca, cl_i, up_i, lo_i, cmap(i,:), 0.15, lbl);
    fprintf(' uy=%.4f (%.1fs)\n', q_cur(end-2), dt);

    q_prev = q_cur;
    F_prev_val = F_val;
end

xlabel('x (m)', 'FontSize', 13); ylabel('y (m)', 'FontSize', 13);
title(sprintf('ANCF Cantilever Progressive Loading\n(Nachbagauer 2011, %d Quadratic Elements, RSVQ)', ne), ...
      'FontSize', 13);
axis equal; legend('FontSize', 8, 'Location', 'southwest'); grid on;

saveas(fig2, fullfile(fileparts(mfilename('fullpath')), 'deformation_progressive.png'));
fprintf('  -> deformation_progressive.png saved\n');

%% === Summary ===
fprintf('\n%s\n', repmat('=', 1, 64));
fprintf('  Verification:\n');
fprintf('    Small uy = %.6e  (ref: 8.099e-4)\n', qs(end-2));
fprintf('    Large uy = %.6f      (ref: 0.7104)\n', ql(end-2));
fprintf('%s\n', repmat('=', 1, 64));


%% ====================================================================
%  Local functions
%  ====================================================================

function [cl, up, lo] = reconstruct_full(qa, ne, L_b, H_b)
    nn = 2*ne + 1;  Le = L_b / ne;
    qg = zeros(nn*4, 1);  qg(5:end) = qa;
    npts = 30;
    cl = []; up = []; lo = [];
    for e = 1:ne
        n1=2*e-1; n2=2*e; n3=2*e+1;
        idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
        qe = qg(idx);
        if e < ne
            xi_arr = linspace(-Le/2, Le/2, npts+1);
            xi_arr = xi_arr(1:end-1);
        else
            xi_arr = linspace(-Le/2, Le/2, npts+1);
        end
        for xi_v = xi_arr
            p0=-xi_v/Le+2*xi_v^2/Le^2;
            p1=1-4*xi_v^2/Le^2;
            p2=xi_v/Le+2*xi_v^2/Le^2;
            x0 = (e-0.5)*Le + xi_v;
            xd = x0 + p0*qe(1)+p1*qe(5)+p2*qe(9);
            yd = p0*qe(2)+p1*qe(6)+p2*qe(10);
            rx = p0*qe(3)+p1*qe(7)+p2*qe(11);
            ry = 1 + p0*qe(4)+p1*qe(8)+p2*qe(12);
            rn = sqrt(rx^2 + ry^2);
            s = H_b / 2;
            cl = [cl; xd, yd]; %#ok<AGROW>
            up = [up; xd+s*rx/rn, yd+s*ry/rn]; %#ok<AGROW>
            lo = [lo; xd-s*rx/rn, yd-s*ry/rn]; %#ok<AGROW>
        end
    end
end

function draw_beam_filled(ax, cl, up, lo, color, alpha, label)
    fill(ax, [up(:,1); flipud(lo(:,1))], [up(:,2); flipud(lo(:,2))], ...
         color, 'FaceAlpha', alpha, 'EdgeColor', 'none');
    plot(ax, up(:,1), up(:,2), '-', 'Color', color, 'LineWidth', 1.5);
    plot(ax, lo(:,1), lo(:,2), '-', 'Color', color, 'LineWidth', 1.5);
    plot(ax, cl(:,1), cl(:,2), '--', 'Color', color, 'LineWidth', 0.7);
    % End caps
    plot(ax, [up(1,1) lo(1,1)], [up(1,2) lo(1,2)], '-', 'Color', color, 'LineWidth', 1.5);
    plot(ax, [up(end,1) lo(end,1)], [up(end,2) lo(end,2)], '-', 'Color', color, 'LineWidth', 1.5);
    % Legend entry
    plot(ax, NaN, NaN, '-', 'Color', color, 'LineWidth', 2, 'DisplayName', label);
end

function Hm = hess_local(q, ne, Le, nn, F_load)
    nd = length(q);
    Hm = zeros(nd, nd);
    eps_val = 1e-7;
    for j = 1:nd
        ej = zeros(nd, 1); ej(j) = eps_val;
        gp = ancf_gradient_cs(q + ej, ne, Le, nn, F_load);
        gm = ancf_gradient_cs(q - ej, ne, Le, nn, F_load);
        Hm(:, j) = (gp - gm) / (2 * eps_val);
    end
    Hm = 0.5 * (Hm + Hm');
end
