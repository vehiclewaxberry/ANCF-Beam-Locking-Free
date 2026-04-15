function [q, total_iter] = ancf_solve_nonlinear_general(energy_func, ne, nn, F_load, n_steps, tol, max_iter)
% ancf_solve_nonlinear_general  通用增量 Newton-Raphson 求解器
%
%   energy_func: 函数句柄 energy_func(qa, ne, Le, nn, F_load)
%   ne:  单元数
%   nn:  节点数 (二次: 2*ne+1, 线性: ne+1)
%   其余参数同 ancf_solve_nonlinear

if nargin < 5 || isempty(n_steps), n_steps = 10;   end
if nargin < 6 || isempty(tol),     tol = 1e-8;     end
if nargin < 7 || isempty(max_iter),max_iter = 50;   end

Le = 2.0 / ne;
nd = (nn - 1) * 4;

q = zeros(nd, 1);
dF = F_load / n_steps;
total_iter = 0;

for step = 1:n_steps
    Fc = dF * step;
    for it = 1:max_iter
        g = ancf_gradient_cs_general(energy_func, q, ne, Le, nn, Fc);
        gn = norm(g);
        total_iter = total_iter + 1;
        if gn < tol
            break;
        end
        Kt = hessian_general(energy_func, q, ne, Le, nn, Fc);
        dq = -Kt \ g;
        q = q + dq;
    end
end
end


function Hm = hessian_general(energy_func, q, ne, Le, nn, F_load)
% 复步梯度 + 中心差分 -> Hessian
nd  = length(q);
Hm  = zeros(nd, nd);
eps_val = 1e-7;
for j = 1:nd
    ej = zeros(nd, 1);
    ej(j) = eps_val;
    gp = ancf_gradient_cs_general(energy_func, q + ej, ne, Le, nn, F_load);
    gm = ancf_gradient_cs_general(energy_func, q - ej, ne, Le, nn, F_load);
    Hm(:, j) = (gp - gm) / (2 * eps_val);
end
Hm = 0.5 * (Hm + Hm');
end
