function g = ancf_gradient_cs_general(energy_func, qa, ne, Le, nn, F_load)
% ancf_gradient_cs_general  通用复步微分梯度
%
%   energy_func: 函数句柄, 签名 energy_func(qa, ne, Le, nn, F_load)
%   g(k) = imag(energy_func(qa + 1i*h*ek, ...)) / h,  h = 1e-30

nd = length(qa);
g  = zeros(nd, 1);
h  = 1e-30;

for k = 1:nd
    qc = complex(qa);
    qc(k) = qc(k) + 1i * h;
    U_c = energy_func(qc, ne, Le, nn, F_load);
    g(k) = imag(U_c) / h;
end
end
