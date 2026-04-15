function U = ancf_energy_standard_cm(qa, ne, Le, nn, F_load)
% ancf_energy_standard_cm  标准CM应变能 (二次单元, 支持复步微分)
%
%   Nachbagauer (2011) Sect. 4.1, Eqs. 12-18
%   平面应力弹性矩阵 D (含Poisson耦合) → 导致Poisson锁定
%   积分: 3-pt Gauss xi × 3-pt Gauss eta (9点/单元)

% --- 材料参数 ---
E_mod = 2.07e11;  nu_val = 0.3;  H = 0.5;  W = 0.1;
G_mod = E_mod / (2.0 * (1.0 + nu_val));
ks    = 10.0*(1.0+nu_val) / (12.0+11.0*nu_val);

% 平面应力弹性矩阵系数 (Eq.16)
c_ps = E_mod / (1.0 - nu_val^2);

% 3-pt Gauss
GP3 = [-sqrt(3.0/5.0), 0.0, sqrt(3.0/5.0)];
GW3 = [5.0/9.0, 8.0/9.0, 5.0/9.0];

% --- 全局 DOF 向量 ---
qg = zeros(nn * 4, 1);
if ~isreal(qa), qg = complex(qg); end
qg(5:end) = qa;
U = qg(1) * 0;

for e = 1:ne
    n1 = 2*e-1;  n2 = 2*e;  n3 = 2*e+1;
    idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
    qe = qg(idx);

    ux0 = qe(1);  uy0 = qe(2);   uxe0 = qe(3);  uye0 = qe(4);
    ux1 = qe(5);  uy1 = qe(6);   uxe1 = qe(7);  uye1 = qe(8);
    ux2 = qe(9);  uy2 = qe(10);  uxe2 = qe(11); uye2 = qe(12);

    for ixi = 1:3
        xi  = GP3(ixi) * Le/2;
        wxi = GW3(ixi) * Le/2;

        % 形函数
        p0  = -xi/Le + 2*xi^2/Le^2;
        p1  =  1     - 4*xi^2/Le^2;
        p2  =  xi/Le + 2*xi^2/Le^2;
        dp0 = -1/Le  + 4*xi/Le^2;
        dp1 =         -8*xi/Le^2;
        dp2 =  1/Le  + 4*xi/Le^2;

        % 轴线导数 (eta=0 时的值)
        rpx0_val = 1 + dp0*ux0 + dp1*ux1 + dp2*ux2;
        rpy0_val =     dp0*uy0 + dp1*uy1 + dp2*uy2;
        % 截面方向
        rex_val =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey_val = 1 + p0*uye0 + p1*uye1 + p2*uye2;
        % 截面方向导数
        rpex_val = dp0*uxe0 + dp1*uxe1 + dp2*uxe2;
        rpey_val = dp0*uye0 + dp1*uye1 + dp2*uye2;

        for ieta = 1:3
            eta  = GP3(ieta) * H/2;
            weta = GW3(ieta) * H/2;

            % 变形梯度 F (Eq.13)
            F11 = rpx0_val + eta * rpex_val;   % dr_x/dxi
            F21 = rpy0_val + eta * rpey_val;   % dr_y/dxi
            F12 = rex_val;                      % dr_x/deta
            F22 = rey_val;                      % dr_y/deta

            % Green-Lagrange 应变 (Eq.12)
            E11 = 0.5 * (F11^2 + F21^2 - 1);
            E22 = 0.5 * (F12^2 + F22^2 - 1);
            gam = F11*F12 + F21*F22;  % = 2*E12

            % 应变能密度 (plane stress D, Eq.16)
            % D = c_ps * [1 nu 0; nu 1 0; 0 0 (1-nu)/2]
            w_den = 0.5 * c_ps * (E11^2 + E22^2 + 2*nu_val*E11*E22 ...
                                  + 0.5*(1-nu_val)*gam^2);

            U = U + w_den * W * wxi * weta;
        end
    end
end

% 外力功
U = U - qa(end-2) * F_load;
end
