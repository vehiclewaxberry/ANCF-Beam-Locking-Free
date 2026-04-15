function [p, dp] = ancf_shapes_linear(xi, Le)
% ancf_shapes_linear  线性Lagrange形函数及其导数
%
%   输入: xi -- 局部坐标 (在 [-Le/2, Le/2] 范围)
%         Le -- 单元长度
%   输出: p  -- [p1, p2] 形函数值
%         dp -- [dp1, dp2] 形函数导数
%
%   Nachbagauer (2011) Eq. 7
%   p1 = (Le/2 - xi)/Le,  p2 = (Le/2 + xi)/Le

p1 = (Le/2 - xi) / Le;
p2 = (Le/2 + xi) / Le;

dp1 = -1 / Le;
dp2 =  1 / Le;

p  = [p1, p2];
dp = [dp1, dp2];
end
