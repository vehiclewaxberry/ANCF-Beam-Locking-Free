function U = ancf_energy_rsvq_full(q_all, ne, Le, nn, EA_val, ksGA_val, EI_val)
% ancf_energy_rsvq_full  全DOF RSVQ 应变能 (支持复步微分)
%
%   接受全DOF向量 q_all (nn*4 维), 不做固支处理, 无外力项
%   用宏观刚度参数: EA, ksGA, EI
%
%   RSVQ: 2-pt Gauss (缩减积分)
%   厚度: 3-pt Lobatto (节点积分)

GP = [-1/sqrt(3), 1/sqrt(3)]; GW = [1.0, 1.0];
LP = [-1.0, 0.0, 1.0]; LW = [1/3, 4/3, 1/3];

U = q_all(1) * 0;  % 保持复数类型兼容

for e = 1:ne
    n1 = 2*e-1;  n2 = 2*e;  n3 = 2*e+1;
    idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
    qe = q_all(idx);

    ux0 = qe(1);  uy0 = qe(2);   uxe0 = qe(3);  uye0 = qe(4);
    ux1 = qe(5);  uy1 = qe(6);   uxe1 = qe(7);  uye1 = qe(8);
    ux2 = qe(9);  uy2 = qe(10);  uxe2 = qe(11); uye2 = qe(12);

    % === RSVQ (2-pt Gauss) ===
    for i = 1:2
        xi = GP(i)*Le/2;  dJ = Le/2;  w = GW(i);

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

        G1 = (rey*rpx - rex*rpy)/sn - 1;
        G2 = (rex*rpx + rey*rpy)/sn;
        Kc = (rex*rpey - rey*rpex)/s;

        U = U + 0.5*(EA_val*G1^2 + ksGA_val*G2^2 + EI_val*Kc^2)*w*dJ;
    end

    % === 厚度 (3-pt Lobatto) ===
    for i = 1:3
        xi = LP(i)*Le/2;  dJ = Le/2;  w = LW(i);

        p0 = -xi/Le + 2*xi^2/Le^2;
        p1 =  1     - 4*xi^2/Le^2;
        p2 =  xi/Le + 2*xi^2/Le^2;

        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;

        Eee = 0.5*(rex^2 + rey^2 - 1);
        U = U + 0.5*EA_val*Eee^2*w*dJ;
    end
end
end
