function U = ancf_energy_rsvq_linear(qa, ne, Le, nn, F_load)
% ancf_energy_rsvq_linear  线性ANCF单元 RSVQ 总势能 (支持复步微分)
%
%   线性单元: nn = ne+1, 每单元2节点, 每节点4DOF, 共8 DOF/单元
%   RSVQ:    1-pt Gauss at xi=0 (缩减积分)
%   厚度:    2-pt Lobatto (两端点, 权重 Le/2 each)
%
%   Nachbagauer (2011) Sect. 4.3 + p.257

% --- 材料参数 ---
E_mod = 2.07e11;  nu_val = 0.3;  H = 0.5;  W = 0.1;
G_mod = E_mod / (2.0 * (1.0 + nu_val));
A_sec = H * W;
Iz    = W * H^3 / 12.0;
ks    = 10.0*(1.0+nu_val) / (12.0+11.0*nu_val);

% --- 全局 DOF 向量 ---
qg = zeros(nn * 4, 1);
if ~isreal(qa), qg = complex(qg); end
qg(5:end) = qa;
U = qg(1) * 0;

iLe = 1.0 / Le;

for e = 1:ne
    % 节点编号 (MATLAB 1-based)
    n1 = e;  n2 = e + 1;
    idx = [(n1-1)*4+(1:4), (n2-1)*4+(1:4)];
    qe = qg(idx);

    % 位移 DOF
    ux0 = qe(1);  uy0 = qe(2);  uxe0 = qe(3);  uye0 = qe(4);
    ux1 = qe(5);  uy1 = qe(6);  uxe1 = qe(7);  uye1 = qe(8);

    % 参考构型 + 位移 = 总坐标
    % 节点1参考: (x=(e-1)*Le, y=0, xe=0, ye=1)
    % 节点2参考: (x=e*Le,     y=0, xe=0, ye=1)
    rx0 = (e-1)*Le + ux0;  ry0 = uy0;
    rex0 = uxe0;           rey0 = 1 + uye0;
    rx1 = e*Le + ux1;      ry1 = uy1;
    rex1 = uxe1;           rey1 = 1 + uye1;

    % === RSVQ (Eq.29): 1-pt Gauss at xi=0 ===
    % S1=S2=0.5, dS1=-1/Le, dS2=1/Le
    rpx  = iLe * (rx1 - rx0);
    rpy  = iLe * (ry1 - ry0);
    rex  = 0.5 * (rex0 + rex1);
    rey  = 0.5 * (rey0 + rey1);
    rpex = iLe * (rex1 - rex0);
    rpey = iLe * (rey1 - rey0);

    s  = rex^2 + rey^2;
    sn = s^0.5;

    G1 = (rey*rpx - rex*rpy) / sn - 1;
    G2 = (rex*rpx + rey*rpy) / sn;
    Kc = (rex*rpey - rey*rpex) / s;

    % 积分权重 = Le (1-pt Gauss on [-Le/2, Le/2])
    U = U + 0.5 * Le * (E_mod*A_sec*G1^2 + ks*G_mod*A_sec*G2^2 + E_mod*Iz*Kc^2);

    % === 厚度 (Eq.30): 2-pt Lobatto (端点) ===
    hw = 0.5 * Le;

    % 左端: r,eta = node 1 slope
    Eee_L = 0.5 * (rex0^2 + rey0^2 - 1);
    U = U + 0.5 * hw * E_mod * A_sec * Eee_L^2;

    % 右端: r,eta = node 2 slope
    Eee_R = 0.5 * (rex1^2 + rey1^2 - 1);
    U = U + 0.5 * hw * E_mod * A_sec * Eee_R^2;
end

% 外力功
U = U - qa(end-2) * F_load;
end
