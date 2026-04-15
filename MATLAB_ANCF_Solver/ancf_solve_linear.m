function q = ancf_solve_linear(ne, F_load)
% ancf_solve_linear  线性化求解 (小变形)
%
%   在 q=0 处线性化: K*q = f
%   K 通过中心差分 Hessian 计算 (使用复步微分梯度)
%   f = -grad(0)

nn = 2*ne + 1;
Le = 2.0 / ne;    % L = 2.0
nd = (nn - 1) * 4;

q0 = zeros(nd, 1);

% 计算 Hessian (刚度矩阵)
K = ancf_hessian(q0, ne, Le, nn, F_load);

% 计算载荷向量
f = -ancf_gradient_cs(q0, ne, Le, nn, F_load);

% 求解
q = K \ f;

end


function Hm = ancf_hessian(q, ne, Le, nn, F_load)
% 复步梯度 + 中心差分 -> Hessian

nd  = length(q);
Hm  = zeros(nd, nd);
eps_val = 1e-7;

for j = 1:nd
    ej = zeros(nd, 1);
    ej(j) = eps_val;
    gp = ancf_gradient_cs(q + ej, ne, Le, nn, F_load);
    gm = ancf_gradient_cs(q - ej, ne, Le, nn, F_load);
    Hm(:, j) = (gp - gm) / (2 * eps_val);
end

% 对称化
Hm = 0.5 * (Hm + Hm');

end
