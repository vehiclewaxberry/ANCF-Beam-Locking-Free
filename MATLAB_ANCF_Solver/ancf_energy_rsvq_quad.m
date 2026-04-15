function U = ancf_energy_rsvq_quad(qa, ne, Le, nn, F_load)
% ancf_energy_rsvq_quad  RSVQ 总势能函数 (支持复步微分)
%
%   输入: qa     -- 活跃 DOF 位移向量 (不含固支节点1的4个DOF)
%         ne     -- 单元数
%         Le     -- 单元长度
%         nn     -- 节点数 (2*ne+1)
%         F_load -- 末端竖向载荷
%   输出: U      -- 总势能 Pi = U_RSVQ + U_thickness - W_ext
%
%   Nachbagauer (2011) Sect. 4.3, Eqs. 26-31

% --- 材料参数 (Sect. 5.1) ---
L_beam = 2.0;  H = 0.5;  W = 0.1;
A_sec  = H * W;
Iz     = W * H^3 / 12.0;
E_mod  = 2.07e11;
nu_val = 0.3;
G_mod  = E_mod / (2.0 * (1.0 + nu_val));
ks     = 10.0*(1.0+nu_val) / (12.0+11.0*nu_val);

% --- 积分格式 ---
% 2-pt Gauss (RSVQ 缩减积分)
GP = [-1.0/sqrt(3.0), 1.0/sqrt(3.0)];
GW = [1.0, 1.0];
% 3-pt Lobatto (厚度项节点积分)
LP = [-1.0, 0.0, 1.0];
LW = [1.0/3.0, 4.0/3.0, 1.0/3.0];

% --- 全局 DOF 向量 (节点1固支) ---
qg = zeros(nn * 4, 1);
if ~isreal(qa)
    qg = complex(qg);
end
qg(5:end) = qa;

% --- 初始化势能 (保持与 qa 相同的数据类型) ---
U = qg(1) * 0;  % 保证复数兼容

for e = 1:ne
    % MATLAB 1-based 节点编号
    n1 = 2*e - 1;
    n2 = 2*e;
    n3 = 2*e + 1;

    % 提取单元 DOF (每节点4个: [ux, uy, uxe, uye])
    idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4), (n3-1)*4+(1:4)];
    qe = qg(idx);

    ux0 = qe(1);  uy0 = qe(2);   uxe0 = qe(3);  uye0 = qe(4);
    ux1 = qe(5);  uy1 = qe(6);   uxe1 = qe(7);  uye1 = qe(8);
    ux2 = qe(9);  uy2 = qe(10);  uxe2 = qe(11); uye2 = qe(12);

    % === RSVQ 应变能 (Eq. 29, 2-pt Gauss 缩减积分) ===
    for i = 1:2
        xi = GP(i) * Le/2;
        dJ = Le/2;
        w  = GW(i);

        % 形函数及导数
        p0  = -xi/Le + 2*xi^2/Le^2;
        p1  =  1     - 4*xi^2/Le^2;
        p2  =  xi/Le + 2*xi^2/Le^2;
        dp0 = -1/Le  + 4*xi/Le^2;
        dp1 =         -8*xi/Le^2;
        dp2 =  1/Le  + 4*xi/Le^2;

        % r' = dr/dxi (轴线切向)
        rpx = 1 + dp0*ux0 + dp1*ux1 + dp2*ux2;
        rpy =     dp0*uy0 + dp1*uy1 + dp2*uy2;

        % r,eta (截面方向)
        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;

        % r',eta (用于曲率)
        rpex = dp0*uxe0 + dp1*uxe1 + dp2*uxe2;
        rpey = dp0*uye0 + dp1*uye1 + dp2*uye2;

        % |r,eta|^2 和 |r,eta|
        s  = rex^2 + rey^2;
        sn = s^0.5;   % 用 ^0.5 保持复步微分兼容

        % 广义应变 (Eqs. 26-28)
        G1 = (rey*rpx - rex*rpy) / sn - 1;   % 轴向
        G2 = (rex*rpx + rey*rpy) / sn;        % 剪切
        K  = (rex*rpey - rey*rpex) / s;        % 曲率

        % U_RSVQ (Eq. 29)
        U = U + 0.5*(E_mod*A_sec*G1^2 + ks*G_mod*A_sec*G2^2 + E_mod*Iz*K^2) * w * dJ;
    end

    % === 厚度应变能 (Eq. 30, 3-pt Lobatto 节点积分) ===
    for i = 1:3
        xi = LP(i) * Le/2;
        dJ = Le/2;
        w  = LW(i);

        p0 = -xi/Le + 2*xi^2/Le^2;
        p1 =  1     - 4*xi^2/Le^2;
        p2 =  xi/Le + 2*xi^2/Le^2;

        rex =     p0*uxe0 + p1*uxe1 + p2*uxe2;
        rey = 1 + p0*uye0 + p1*uye1 + p2*uye2;

        % Eeta_eta = 0.5*(|r,eta|^2 - 1) (Eq. 30)
        Eee = 0.5 * (rex^2 + rey^2 - 1);
        % U_thickness (Eq. 30)
        U = U + 0.5 * E_mod * A_sec * Eee^2 * w * dJ;
    end
end

% 外力功: 末端节点 y 方向载荷
% qa(end-2) 对应最后节点的 uy
U = U - qa(end-2) * F_load;

end
