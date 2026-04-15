function g = ancf_gradient_cs(qa, ne, Le, nn, F_load)
% ancf_gradient_cs  复步微分梯度
%
%   g(k) = imag( energy(qa + 1i*h*ek) ) / h,  h = 1e-30
%   精度 ~1e-15, 远优于有限差分的 ~1e-8

nd = length(qa);
g  = zeros(nd, 1);
h  = 1e-30;

for k = 1:nd
    qc = complex(qa);
    qc(k) = qc(k) + 1i * h;
    U_c = ancf_energy_rsvq_quad(qc, ne, Le, nn, F_load);
    g(k) = imag(U_c) / h;
end

end
