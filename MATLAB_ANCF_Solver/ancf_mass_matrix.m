function M = ancf_mass_matrix(ne, Le, nn, rhoA_val, rhoI_val)
% ancf_mass_matrix  ANCF 一致质量矩阵 (二次单元, 全DOF)
%
%   M = rho * W * int int S'*S d_xi d_eta
%
%   eta 积分解析:
%     int_{-H/2}^{H/2} 1 d_eta = H    -> rhoA = rho*H*W = rho*A
%     int_{-H/2}^{H/2} eta d_eta = 0   -> 位移-斜率交叉项为零
%     int_{-H/2}^{H/2} eta^2 d_eta = H^3/12 -> rhoI = rho*Iz*W...
%
%   实际输入 rhoA_val, rhoI_val 为宏观参数:
%     rhoA_val: 位移-位移耦合系数 (= rho*A 或直接给定)
%     rhoI_val: 斜率-斜率耦合系数 (= rho*Iz 或直接给定)
%
%   xi 积分: 3-pt Gauss (精确积分二次×二次=4次多项式)
%
%   输出: M — (nn*4 x nn*4) 全DOF质量矩阵

M = zeros(nn * 4, nn * 4);

% 3-pt Gauss
gp3 = [-sqrt(3/5), 0.0, sqrt(3/5)];
gw3 = [5/9, 8/9, 5/9];

for e = 1:ne
    % 二次单元3节点 (MATLAB 1-based)
    nodes = [2*e-1, 2*e, 2*e+1];

    for ig = 1:3
        xi = gp3(ig) * Le/2;
        wt = gw3(ig) * Le/2;

        % 二次Lagrange形函数
        p = [-xi/Le + 2*xi^2/Le^2, ...
              1     - 4*xi^2/Le^2, ...
              xi/Le + 2*xi^2/Le^2];

        for k = 1:3
            for m = 1:3
                pm = p(k) * p(m) * wt;
                nk = nodes(k);
                nm = nodes(m);

                % 位移DOF: rhoA * phi_k * phi_m
                M((nk-1)*4+1, (nm-1)*4+1) = M((nk-1)*4+1, (nm-1)*4+1) + rhoA_val * pm;  % ux-ux
                M((nk-1)*4+2, (nm-1)*4+2) = M((nk-1)*4+2, (nm-1)*4+2) + rhoA_val * pm;  % uy-uy

                % 斜率DOF: rhoI * phi_k * phi_m
                M((nk-1)*4+3, (nm-1)*4+3) = M((nk-1)*4+3, (nm-1)*4+3) + rhoI_val * pm;  % uxe-uxe
                M((nk-1)*4+4, (nm-1)*4+4) = M((nk-1)*4+4, (nm-1)*4+4) + rhoI_val * pm;  % uye-uye
            end
        end
    end
end
end
