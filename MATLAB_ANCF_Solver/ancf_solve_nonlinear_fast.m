function [q, total_iter, t_info] = ancf_solve_nonlinear_fast(ne, F_load, n_steps, tol, max_iter)
% ancf_solve_nonlinear_fast  优化版 Newton-Raphson (解析梯度 + 差分Hessian)
%
%   使用 ancf_internal_force_quad (解析梯度) 替代复步微分.
%   Hessian 仍用中心差分, 但基于解析梯度 (比基于复步的快 nd 倍).
%
%   总加速: ~30-50x vs ancf_solve_nonlinear.m

if nargin < 3, n_steps = 10;   end
if nargin < 4, tol = 1e-8;     end
if nargin < 5, max_iter = 50;  end

nn = 2*ne + 1;
Le = 2.0 / ne;
nd = (nn - 1) * 4;

q = zeros(nd, 1);
dF = F_load / n_steps;
total_iter = 0;

t_grad = 0;
t_hess = 0;
t_solve = 0;

for step = 1:n_steps
    Fc = dF * step;
    for it = 1:max_iter
        % Analytical gradient
        tic_g = tic;
        g = ancf_internal_force_quad(q, ne, Le, nn, Fc);
        t_grad = t_grad + toc(tic_g);

        gn = norm(g);
        total_iter = total_iter + 1;
        if gn < tol
            break;
        end

        % Hessian via central FD on analytical gradient
        tic_h = tic;
        Kt = hessian_analytical(q, ne, Le, nn, Fc, nd);
        t_hess = t_hess + toc(tic_h);

        % Linear solve
        tic_s = tic;
        dq = -Kt \ g;
        t_solve = t_solve + toc(tic_s);

        q = q + dq;
    end
end

t_info.grad  = t_grad;
t_info.hess  = t_hess;
t_info.solve = t_solve;
t_info.total = t_grad + t_hess + t_solve;

end


function Hm = hessian_analytical(q, ne, Le, nn, F_load, nd)
% Central FD Hessian using analytical gradient
eps_val = 1e-7;
Hm = zeros(nd, nd);
for j = 1:nd
    ej = zeros(nd, 1);
    ej(j) = eps_val;
    gp = ancf_internal_force_quad(q + ej, ne, Le, nn, F_load);
    gm = ancf_internal_force_quad(q - ej, ne, Le, nn, F_load);
    Hm(:, j) = (gp - gm) / (2 * eps_val);
end
Hm = 0.5 * (Hm + Hm');
end
