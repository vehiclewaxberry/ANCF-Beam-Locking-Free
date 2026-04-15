%% main_flexible_pendulum.m
%  ANCF 柔性摆动力学 — Gerstmayr & Shabana (2006) Sect. 7.2
%  4 quadratic ANCF elements, RSVQ strain energy, RK4 time integration
%  悬臂梁, 初始水平, 有初始角速度和重力

clear; clc;

% === Gerstmayr & Shabana (2006) 宏观参数 ===
L_beam = 2.0;
rhoA   = 0.1;           % kg/m
EA     = 10000.0;        % N
EI     = 0.5;            % N*m^2
nu_val = 0.3;
ks     = 10*(1+nu_val)/(12+11*nu_val);
ksGA   = ks * EA / (2*(1+nu_val));
rhoI   = 5e-4;           % kg*m (artificially raised for stability)
g_acc  = 9.81;
omega0 = 4.0;            % rad/s

NE     = 4;
dt_sim = 1e-4;
T_end  = 2.0;
n_save = 120;

sep = repmat('=', 1, 66);
fprintf('%s\n', repmat('=', 1, 66));
fprintf('  ANCF Flexible Pendulum -- Gerstmayr & Shabana (2006) Sect. 7.2\n');
fprintf('  %d quadratic ANCF elements, RSVQ, RK4\n', NE);
fprintf('%s\n', repmat('=', 1, 66));

% 分析参数
flex_ratio = rhoA * g_acc * L_beam^3 / EI;
omega1_approx = (1.875)^2 / L_beam^2 * sqrt(EI / rhoA);
total_mass = rhoA * L_beam;
E_kin_init = 0.5 * rhoA * omega0^2 * L_beam^3 / 3;

fprintf('\n  Parameters:\n');
fprintf('    L=%.1f m, rhoA=%.2f kg/m, EA=%.0f N, EI=%.1f N*m^2\n', L_beam, rhoA, EA, EI);
fprintf('    ksGA=%.1f N, rhoI=%.1e kg*m\n', ksGA, rhoI);
fprintf('    omega0=%.1f rad/s, g=%.2f m/s^2\n', omega0, g_acc);
fprintf('  Flexibility ratio rhoA*g*L^3/EI = %.1f\n', flex_ratio);
fprintf('  Approx 1st bending freq omega1 = %.2f rad/s\n', omega1_approx);
fprintf('  Initial kinetic energy (rigid approx) = %.4f J\n', E_kin_init);
fprintf('  Total mass = %.4f kg\n', total_mass);
fprintf('  Simulation: T=%.1fs, dt=%.0e, NE=%d\n', T_end, dt_sim, NE);

%% === 预计算 ===
ne = NE;
nn = 2*ne + 1;
Le = L_beam / ne;
nd = (nn - 1) * 4;  % active DOFs (node 1 clamped)

fprintf('\n  Building mass matrix...');
M_full = ancf_mass_matrix(ne, Le, nn, rhoA, rhoI);

% 重力载荷向量 (全DOF)
F_grav_full = build_gravity(ne, Le, nn, rhoA, g_acc);

% 去除固支节点 (node 1: DOF 1-4)
free = 5:(nn*4);
M_red = M_full(free, free);
F_grav_red = F_grav_full(free);
M_inv = inv(M_red);
fprintf(' M_inv precomputed (%dx%d)\n', nd, nd);

Minv_Fgrav = M_inv * F_grav_red;

%% === RK4 时间积分 ===
q = zeros(nd, 1);
v = zeros(nd, 1);

% 初始条件: 水平梁, 角速度 omega0
for node_idx = 2:nn
    s_n = (node_idx - 1) * Le / 2;  % 参考 x 坐标
    i = (node_idx - 2) * 4;          % active DOF offset (0-based)
    v(i + 2) = -omega0 * s_n;        % uy velocity (downward)
    v(i + 3) = omega0;               % uxe rotation rate
end

n_steps = round(T_end / dt_sim);
save_every = max(1, floor(n_steps / n_save));

% 初始末端位置
pts0 = reconstruct_beam(q, ne, Le);
tip0 = pts0(end, :);

% 初始能量
E_kin0 = 0.5 * v' * M_red * v;
E_str0 = real(energy_cantilever(q, ne, Le, nn, EA, ksGA, EI));
E_grav0 = -F_grav_red' * q;

% 存储
t_hist = 0;
tip_x_hist = tip0(1);
tip_y_hist = tip0(2);
energy_hist = E_kin0 + E_str0 + E_grav0;
snap_t = 0;
snap_q = {q};

fprintf('  Starting time integration: T=%.1fs, dt=%.0e, %d steps\n', T_end, dt_sim, n_steps);
fprintf('  Initial kinetic energy: %.6f J\n', E_kin0);
t_wall = tic;

for step = 1:n_steps
    % RK4
    k1v = accel_func(q, M_inv, Minv_Fgrav, ne, Le, nn, EA, ksGA, EI);
    k1q = v;

    k2v = accel_func(q + 0.5*dt_sim*k1q, M_inv, Minv_Fgrav, ne, Le, nn, EA, ksGA, EI);
    k2q = v + 0.5*dt_sim*k1v;

    k3v = accel_func(q + 0.5*dt_sim*k2q, M_inv, Minv_Fgrav, ne, Le, nn, EA, ksGA, EI);
    k3q = v + 0.5*dt_sim*k2v;

    k4v = accel_func(q + dt_sim*k3q, M_inv, Minv_Fgrav, ne, Le, nn, EA, ksGA, EI);
    k4q = v + dt_sim*k3v;

    q = q + dt_sim/6 * (k1q + 2*k2q + 2*k3q + k4q);
    v = v + dt_sim/6 * (k1v + 2*k2v + 2*k3v + k4v);

    t_cur = step * dt_sim;

    if mod(step, save_every) == 0 || step == n_steps
        pts = reconstruct_beam(q, ne, Le);
        tip = pts(end, :);
        t_hist(end+1) = t_cur;
        tip_x_hist(end+1) = tip(1);
        tip_y_hist(end+1) = tip(2);

        E_kin = 0.5 * v' * M_red * v;
        E_str = real(energy_cantilever(q, ne, Le, nn, EA, ksGA, EI));
        E_grav = -F_grav_red' * q;
        energy_hist(end+1) = E_kin + E_str + E_grav;

        snap_t(end+1) = t_cur;
        snap_q{end+1} = q;

        if mod(step, save_every * 10) == 0
            elapsed = toc(t_wall);
            fprintf('    t=%.4fs  tip=(%.4f, %.4f)  E_total=%.4e  [%.1fs]\n', ...
                    t_cur, tip(1), tip(2), E_kin+E_str+E_grav, elapsed);
        end
    end
end

elapsed = toc(t_wall);
fprintf('  Simulation complete! Total time %.1fs\n', elapsed);

%% === 能量守恒检查 ===
E0 = energy_hist(1);
if abs(E0) > 1e-20
    E_drift = abs(energy_hist(end) - E0) / abs(E0);
    drift_str = 'GOOD';
    if E_drift >= 0.01, drift_str = 'CHECK dt'; end
    fprintf('  Energy drift: %.2e (%s)\n', E_drift, drift_str);
end

%% === Plot 1: 2x2 dynamics ===
fig1 = figure('Position', [100 100 1200 850]);

subplot(2,2,1);
plot(t_hist, tip_x_hist, 'b-', 'LineWidth', 1.5);
xlabel('Time (s)', 'FontSize', 12); ylabel('Tip x (m)', 'FontSize', 12);
title('(a) Tip x-position', 'FontSize', 12); grid on;

subplot(2,2,2);
plot(t_hist, tip_y_hist, 'r-', 'LineWidth', 1.5);
xlabel('Time (s)', 'FontSize', 12); ylabel('Tip y (m)', 'FontSize', 12);
title('(b) Tip y-position', 'FontSize', 12); grid on;

subplot(2,2,3);
plot(tip_x_hist, tip_y_hist, '-', 'Color', [0.85 0.33 0.1], 'LineWidth', 1.2);
hold on;
plot(tip_x_hist(1), tip_y_hist(1), 'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g');
plot(tip_x_hist(end), tip_y_hist(end), 'rs', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
xlabel('Tip x (m)', 'FontSize', 12); ylabel('Tip y (m)', 'FontSize', 12);
title('(c) Tip trajectory', 'FontSize', 12);
axis equal; legend('Trajectory', 'Start', 'End', 'FontSize', 10); grid on;

subplot(2,2,4);
if abs(E0) > 1e-20
    E_rel = (energy_hist - E0) / abs(E0);
    plot(t_hist, E_rel, 'k-', 'LineWidth', 1.2);
    ylabel('(E - E_0) / |E_0|', 'FontSize', 12);
else
    plot(t_hist, energy_hist, 'k-', 'LineWidth', 1.2);
    ylabel('Total Energy', 'FontSize', 12);
end
xlabel('Time (s)', 'FontSize', 12);
title('(d) Energy conservation', 'FontSize', 12); grid on;

sgtitle(sprintf('ANCF Flexible Pendulum -- Gerstmayr & Shabana (2006)\n%d Elements, EA=%g, EI=%g, rhoA=%g, omega0=%g rad/s', ...
        ne, EA, EI, rhoA, omega0), 'FontSize', 13);

saveas(fig1, fullfile(fileparts(mfilename('fullpath')), 'pendulum_dynamics.png'));
fprintf('\n  -> pendulum_dynamics.png saved\n');

%% === Plot 2: 变形快照 ===
fig2 = figure('Position', [100 100 1000 700]);
n_snaps = min(15, length(snap_q));
snap_idx = round(linspace(1, length(snap_q), n_snaps));
cmap = parula(n_snaps);

for si = 1:n_snaps
    idx = snap_idx(si);
    q_s = snap_q{idx};
    pts = reconstruct_beam(q_s, ne, Le);
    alpha_val = 0.3 + 0.7 * ((si-1) / (n_snaps-1));
    plot(pts(:,1), pts(:,2), '-', 'Color', [cmap(si,:) alpha_val], 'LineWidth', 1.5);
    hold on;
end

% 固支端标记
plot(0, 0, 'k^', 'MarkerSize', 12, 'MarkerFaceColor', 'k');
plot([0 L_beam], [0 0], 'k--', 'LineWidth', 1, 'Color', [0 0 0 0.3]);

colormap(parula);
cb = colorbar;
cb.Label.String = 'Time (s)';
clim([0 T_end]);

xlabel('x (m)', 'FontSize', 13); ylabel('y (m)', 'FontSize', 13);
title(sprintf('ANCF Flexible Pendulum -- Deformation Snapshots\nGerstmayr & Shabana (2006), %d Elements, T=%.1fs, dt=%.0es', ...
      ne, T_end, dt_sim), 'FontSize', 13);
axis equal; grid on;

saveas(fig2, fullfile(fileparts(mfilename('fullpath')), 'pendulum_snapshots.png'));
fprintf('  -> pendulum_snapshots.png saved\n');

%% === 总结 ===
fprintf('\n%s\n', repmat('=', 1, 66));
fprintf('  Simulation summary:\n');
fprintf('    Final tip: (%.4f, %.4f) m\n', tip_x_hist(end), tip_y_hist(end));
if abs(E0) > 1e-20
    fprintf('    Energy drift: %.2e\n', E_drift);
end
fprintf('%s\n', repmat('=', 1, 66));
fprintf('\nStage 3 pendulum complete\n');


%% ====================================================================
%  Local functions
%  ====================================================================

function a = accel_func(q, M_inv, Minv_Fgrav, ne, Le, nn, EA_v, ksGA_v, EI_v)
    Q_int = internal_force_pend(q, ne, Le, nn, EA_v, ksGA_v, EI_v);
    a = Minv_Fgrav - M_inv * Q_int;
end

function f = internal_force_pend(q, ne, Le, nn, EA_v, ksGA_v, EI_v)
    nd = length(q);
    f = zeros(nd, 1);
    h = 1e-30;
    for k = 1:nd
        qc = complex(q);
        qc(k) = qc(k) + 1i * h;
        f(k) = imag(energy_cantilever(qc, ne, Le, nn, EA_v, ksGA_v, EI_v)) / h;
    end
end

function U = energy_cantilever(qa, ne, Le, nn, EA_v, ksGA_v, EI_v)
    % RSVQ energy for cantilever (node 1 clamped)
    GP = [-1/sqrt(3), 1/sqrt(3)]; GW = [1.0, 1.0];
    LP = [-1.0, 0.0, 1.0]; LW = [1/3, 4/3, 1/3];

    qg = zeros(nn*4, 1);
    if ~isreal(qa), qg = complex(qg); end
    qg(5:end) = qa;
    U = qg(1) * 0;

    for e = 1:ne
        n1 = 2*e-1; n2 = 2*e; n3 = 2*e+1;
        idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
        qe = qg(idx);
        ux0=qe(1); uy0=qe(2); xe0=qe(3); ye0=qe(4);
        ux1=qe(5); uy1=qe(6); xe1=qe(7); ye1=qe(8);
        ux2=qe(9); uy2=qe(10);xe2=qe(11);ye2=qe(12);

        for i = 1:2
            xi=GP(i)*Le/2; dJ=Le/2; w=GW(i);
            p0=-xi/Le+2*xi^2/Le^2; p1=1-4*xi^2/Le^2; p2=xi/Le+2*xi^2/Le^2;
            d0=-1/Le+4*xi/Le^2; d1=-8*xi/Le^2; d2=1/Le+4*xi/Le^2;
            rpx=1+d0*ux0+d1*ux1+d2*ux2; rpy=d0*uy0+d1*uy1+d2*uy2;
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2;
            rpex=d0*xe0+d1*xe1+d2*xe2; rpey=d0*ye0+d1*ye1+d2*ye2;
            s=rex^2+rey^2; sn=s^0.5;
            G1=(rey*rpx-rex*rpy)/sn-1; G2=(rex*rpx+rey*rpy)/sn;
            Kc=(rex*rpey-rey*rpex)/s;
            U = U + 0.5*(EA_v*G1^2+ksGA_v*G2^2+EI_v*Kc^2)*w*dJ;
        end
        for i = 1:3
            xi=LP(i)*Le/2; dJ=Le/2; w=LW(i);
            p0=-xi/Le+2*xi^2/Le^2; p1=1-4*xi^2/Le^2; p2=xi/Le+2*xi^2/Le^2;
            rex=p0*xe0+p1*xe1+p2*xe2; rey=1+p0*ye0+p1*ye1+p2*ye2;
            Eee=0.5*(rex^2+rey^2-1);
            U = U + 0.5*EA_v*Eee^2*w*dJ;
        end
    end
end

function F_grav = build_gravity(ne, Le, nn, rhoA_v, g_val)
    F_grav = zeros(nn * 4, 1);
    gp3 = [-sqrt(3/5), 0.0, sqrt(3/5)];
    gw3 = [5/9, 8/9, 5/9];
    for e = 1:ne
        nodes = [2*e-1, 2*e, 2*e+1];
        for ig = 1:3
            xi = gp3(ig) * Le/2;
            wt = gw3(ig) * Le/2;
            p = [-xi/Le+2*xi^2/Le^2, 1-4*xi^2/Le^2, xi/Le+2*xi^2/Le^2];
            for k = 1:3
                F_grav((nodes(k)-1)*4 + 2) = F_grav((nodes(k)-1)*4 + 2) ...
                    + (-rhoA_v * g_val * p(k) * wt);
            end
        end
    end
end

function pts = reconstruct_beam(qa, ne, Le)
    nn = 2*ne + 1;
    qg = zeros(nn*4, 1);
    qg(5:end) = qa;
    npts = 20;
    pts = [];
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
            xd = x0 + p0*qe(1) + p1*qe(5) + p2*qe(9);
            yd = p0*qe(2) + p1*qe(6) + p2*qe(10);
            pts = [pts; xd, yd]; %#ok<AGROW>
        end
    end
end
