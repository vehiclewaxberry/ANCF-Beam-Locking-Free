function [q, total_iter] = ancf_solve_nonlinear(ne, F_load, n_steps, tol, max_iter)
% ancf_solve_nonlinear  增量 Newton-Raphson 求解 (大变形)
%
%   输入: ne       -- 单元数
%         F_load   -- 总末端载荷
%         n_steps  -- 载荷步数 (默认 10)
%         tol      -- 收敛容限 (默认 1e-8)
%         max_iter -- 每步最大迭代次数 (默认 50)
%   输出: q          -- 收敛后的 DOF 向量
%         total_iter -- 总迭代次数

if nargin < 3, n_steps = 10;   end
if nargin < 4, tol = 1e-8;     end
if nargin < 5, max_iter = 50;  end

nn = 2*ne + 1;
Le = 2.0 / ne;    % L = 2.0
nd = (nn - 1) * 4;

q = zeros(nd, 1);
dF = F_load / n_steps;
total_iter = 0;

for step = 1:n_steps
    Fc = dF * step;
    for it = 1:max_iter
        g = ancf_gradient_cs(q, ne, Le, nn, Fc);
        gn = norm(g);
        total_iter = total_iter + 1;
        if gn < tol
            break;
        end
        Kt = ancf_hessian_nonlinear(q, ne, Le, nn, Fc);
        dq = -Kt \ g;
        q = q + dq;
    end
end

end


function Hm = ancf_hessian_nonlinear(q, ne, Le, nn, F_load)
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

Hm = 0.5 * (Hm + Hm');

end
