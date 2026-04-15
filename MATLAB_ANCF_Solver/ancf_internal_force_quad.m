function g = ancf_internal_force_quad(qa, ne, Le, nn, F_load)
% ancf_internal_force_quad  解析内力向量 (梯度 dPi/dq)
%
%   解析链式法则计算, 替代复步微分.
%   一次遍历所有单元+积分点, 直接得到 nd 维梯度向量.
%   比复步微分快 ~nd 倍 (nd=32 for ne=4).
%
%   返回: g -- (nd x 1) 梯度向量 = f_int - f_ext

% --- 材料参数 ---
A_sec = 0.5 * 0.1;
Iz    = 0.1 * 0.5^3 / 12.0;
E_mod = 2.07e11;
nu_val = 0.3;
G_mod = E_mod / (2.0 * (1.0 + nu_val));
ks    = 10.0*(1.0+nu_val) / (12.0+11.0*nu_val);

EA   = E_mod * A_sec;
ksGA = ks * G_mod * A_sec;
EIz  = E_mod * Iz;

% --- 积分格式 ---
GP = [-1.0/sqrt(3.0), 1.0/sqrt(3.0)];
GW = [1.0, 1.0];
LP = [-1.0, 0.0, 1.0];
LW = [1.0/3.0, 4.0/3.0, 1.0/3.0];

% --- 全局 DOF ---
nd = length(qa);
qg = zeros(nn * 4, 1);
qg(5:end) = qa;

g_full = zeros(nn * 4, 1);

for e = 1:ne
    n1 = 2*e-1;  n2 = 2*e;  n3 = 2*e+1;
    idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
    qe = qg(idx);

    ux0 = qe(1);  uy0 = qe(2);   uxe0 = qe(3);  uye0 = qe(4);
    ux1 = qe(5);  uy1 = qe(6);   uxe1 = qe(7);  uye1 = qe(8);
    ux2 = qe(9);  uy2 = qe(10);  uxe2 = qe(11); uye2 = qe(12);

    fe = zeros(12, 1);

    % === RSVQ (2-pt Gauss) ===
    for i = 1:2
        xi = GP(i) * Le/2;
        wdJ = GW(i) * Le/2;

        p0  = -xi/Le + 2*xi^2/Le^2;
        p1  =  1     - 4*xi^2/Le^2;
        p2  =  xi/Le + 2*xi^2/Le^2;
        dp0 = -1/Le  + 4*xi/Le^2;
        dp1 =         -8*xi/Le^2;
        dp2 =  1/Le  + 4*xi/Le^2;

        rpx  = 1 + dp0*ux0  + dp1*ux1  + dp2*ux2;
        rpy  =     dp0*uy0  + dp1*uy1  + dp2*uy2;
        rex  =     p0*uxe0  + p1*uxe1  + p2*uxe2;
        rey  = 1 + p0*uye0  + p1*uye1  + p2*uye2;
        rpex =     dp0*uxe0 + dp1*uxe1 + dp2*uxe2;
        rpey =     dp0*uye0 + dp1*uye1 + dp2*uye2;

        s  = rex^2 + rey^2;
        sn = sqrt(s);
        inv_sn = 1/sn;
        inv_s  = 1/s;

        num1 = rey*rpx - rex*rpy;
        num2 = rex*rpx + rey*rpy;
        num3 = rex*rpey - rey*rpex;

        G1 = num1*inv_sn - 1;
        G2 = num2*inv_sn;
        Kc = num3*inv_s;

        % --- 应变对中间量的偏导数 ---
        % dG1/d(rpx,rpy,rex,rey)
        dG1_drpx = rey*inv_sn;
        dG1_drpy = -rex*inv_sn;
        dG1_drex = -rpy*inv_sn - num1*rex*inv_s*inv_sn;
        dG1_drey = rpx*inv_sn  - num1*rey*inv_s*inv_sn;

        % dG2/d(rpx,rpy,rex,rey)
        dG2_drpx = rex*inv_sn;
        dG2_drpy = rey*inv_sn;
        dG2_drex = rpx*inv_sn - num2*rex*inv_s*inv_sn;
        dG2_drey = rpy*inv_sn - num2*rey*inv_s*inv_sn;

        % dK/d(rex,rey,rpex,rpey)
        dK_drex  = rpey*inv_s - num3*2*rex*inv_s^2;
        dK_drey  = -rpex*inv_s - num3*2*rey*inv_s^2;
        dK_drpex = -rey*inv_s;
        dK_drpey = rex*inv_s;

        % --- 应力加权导数 ---
        S1 = EA * G1;
        S2 = ksGA * G2;
        S3 = EIz * Kc;

        Frpx  = S1*dG1_drpx + S2*dG2_drpx;
        Frpy  = S1*dG1_drpy + S2*dG2_drpy;
        Frex  = S1*dG1_drex + S2*dG2_drex + S3*dK_drex;
        Frey  = S1*dG1_drey + S2*dG2_drey + S3*dK_drey;
        Frpex = S3*dK_drpex;
        Frpey = S3*dK_drpey;

        % --- 组装到单元内力 (3个节点) ---
        pv  = [p0,  p1,  p2];
        dpv = [dp0, dp1, dp2];

        for n = 1:3
            base = (n-1)*4;
            fe(base+1) = fe(base+1) + (Frpx * dpv(n)) * wdJ;                          % ux
            fe(base+2) = fe(base+2) + (Frpy * dpv(n)) * wdJ;                          % uy
            fe(base+3) = fe(base+3) + (Frex*pv(n) + Frpex*dpv(n)) * wdJ;              % uxe
            fe(base+4) = fe(base+4) + (Frey*pv(n) + Frpey*dpv(n)) * wdJ;              % uye
        end
    end

    % === 厚度 (3-pt Lobatto) ===
    for i = 1:3
        xi = LP(i) * Le/2;
        wdJ = LW(i) * Le/2;

        p0 = -xi/Le + 2*xi^2/Le^2;
        p1 =  1     - 4*xi^2/Le^2;
        p2 =  xi/Le + 2*xi^2/Le^2;

        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;

        Eee = 0.5 * (rex^2 + rey^2 - 1);
        coeff = EA * Eee * wdJ;

        pv = [p0, p1, p2];
        for n = 1:3
            base = (n-1)*4;
            fe(base+3) = fe(base+3) + coeff * rex * pv(n);    % uxe
            fe(base+4) = fe(base+4) + coeff * rey * pv(n);    % uye
        end
    end

    % 组装到全局
    g_full(idx) = g_full(idx) + fe;
end

% 提取活跃 DOF 并减去外力
g = g_full(5:end);
g(end-2) = g(end-2) - F_load;

end
