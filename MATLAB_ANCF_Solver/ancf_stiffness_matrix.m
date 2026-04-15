function K = ancf_stiffness_matrix(ne, Le, nn, EA_val, ksGA_val, EI_val)
% ancf_stiffness_matrix  线性化刚度矩阵 (全DOF, q=0处)
%
%   K = d^2U/dq^2 |_{q=0}
%   使用复步微分梯度 + 前向差分 Hessian
%
%   输出: K — (nn*4 x nn*4) 全DOF刚度矩阵

nd = nn * 4;
q0 = zeros(nd, 1);
h  = 1e-30;
eps_val = 1e-7;

% 复步微分梯度 (内部函数)
    function g = grad_full(q)
        g = zeros(nd, 1);
        for kk = 1:nd
            qc = complex(q);
            qc(kk) = qc(kk) + 1i * h;
            g(kk) = imag(ancf_energy_rsvq_full(qc, ne, Le, nn, EA_val, ksGA_val, EI_val)) / h;
        end
    end

% 前向差分 Hessian (与 Python 一致)
g0 = grad_full(q0);
Km = zeros(nd, nd);
for j = 1:nd
    ej = zeros(nd, 1);
    ej(j) = eps_val;
    gp = grad_full(q0 + ej);
    Km(:, j) = (gp - g0) / eps_val;
end

% 对称化
K = 0.5 * (Km + Km');
end
