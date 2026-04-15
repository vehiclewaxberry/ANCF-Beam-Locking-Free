function U = ancf_energy_rsvq_quad_gauss(qa, ne, Le, nn, F_load, gp_rsvq, gw_rsvq)
% ancf_energy_rsvq_quad_gauss  参数化Gauss积分阶数的RSVQ势能
%
%   gp_rsvq, gw_rsvq: RSVQ 项的 Gauss 积分点和权重 (参考区间 [-1,1])
%   厚度项固定使用 3-pt Lobatto
%   用于缩减积分(2-pt) vs 完全积分(3-pt) 对比

% --- 材料参数 ---
E_mod = 2.07e11;  nu_val = 0.3;  H = 0.5;  W = 0.1;
G_mod = E_mod / (2.0 * (1.0 + nu_val));
A_sec = H * W;
Iz    = W * H^3 / 12.0;
ks    = 10.0*(1.0+nu_val) / (12.0+11.0*nu_val);

% 厚度: 3-pt Lobatto (固定)
LP = [-1.0, 0.0, 1.0];
LW = [1.0/3.0, 4.0/3.0, 1.0/3.0];

ngp = length(gp_rsvq);

% --- 全局 DOF ---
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

    % === RSVQ (参数化 Gauss 积分) ===
    for i = 1:ngp
        xi = gp_rsvq(i) * Le/2;
        dJ = Le/2;
        w  = gw_rsvq(i);

        p0  = -xi/Le + 2*xi^2/Le^2;
        p1  =  1     - 4*xi^2/Le^2;
        p2  =  xi/Le + 2*xi^2/Le^2;
        dp0 = -1/Le  + 4*xi/Le^2;
        dp1 =         -8*xi/Le^2;
        dp2 =  1/Le  + 4*xi/Le^2;

        rpx = 1 + dp0*ux0 + dp1*ux1 + dp2*ux2;
        rpy =     dp0*uy0 + dp1*uy1 + dp2*uy2;
        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;
        rpex = dp0*uxe0 + dp1*uxe1 + dp2*uxe2;
        rpey = dp0*uye0 + dp1*uye1 + dp2*uye2;

        s  = rex^2 + rey^2;
        sn = s^0.5;

        G1 = (rey*rpx - rex*rpy) / sn - 1;
        G2 = (rex*rpx + rey*rpy) / sn;
        Kc = (rex*rpey - rey*rpex) / s;

        U = U + 0.5*(E_mod*A_sec*G1^2 + ks*G_mod*A_sec*G2^2 + E_mod*Iz*Kc^2) * w * dJ;
    end

    % === 厚度 (3-pt Lobatto, 固定) ===
    for i = 1:3
        xi = LP(i) * Le/2;
        dJ = Le/2;
        w  = LW(i);

        p0 = -xi/Le + 2*xi^2/Le^2;
        p1 =  1     - 4*xi^2/Le^2;
        p2 =  xi/Le + 2*xi^2/Le^2;

        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;

        Eee = 0.5 * (rex^2 + rey^2 - 1);
        U = U + 0.5 * E_mod * A_sec * Eee^2 * w * dJ;
    end
end

U = U - qa(end-2) * F_load;
end
