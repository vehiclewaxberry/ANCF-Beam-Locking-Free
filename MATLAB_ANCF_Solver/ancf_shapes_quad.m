function [p, dp] = ancf_shapes_quad(xi, Le)
% ancf_shapes_quad  二次Lagrange形函数及其导数
%
%   输入: xi -- 局部坐标 (在 [-Le/2, Le/2] 范围)
%         Le -- 单元长度
%   输出: p  -- [p0, p1, p2] 形函数值
%         dp -- [d0, d1, d2] 形函数导数 (对 xi 求导)
%
%   对应 Nachbagauer (2011) Eq. 11 的局部坐标形式

p0 = -xi/Le + 2*xi^2/Le^2;
p1 =  1     - 4*xi^2/Le^2;
p2 =  xi/Le + 2*xi^2/Le^2;

dp0 = -1/Le + 4*xi/Le^2;
dp1 =        -8*xi/Le^2;
dp2 =  1/Le + 4*xi/Le^2;

p  = [p0, p1, p2];
dp = [dp0, dp1, dp2];
end
