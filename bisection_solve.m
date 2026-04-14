function tau = bisection_solve(func, a, b, tol)
% BISECTION_SOLVE - 二分法求解方程 func(tau) = 0
%
% Inputs:
%   func - Function handle
%   a, b - Search interval
%   tol  - Tolerance (optional, default 1e-6)
%
% Outputs:
%   tau - Root of the equation
%
% Author: Jun MA
% Date: 2025
%%  
    if nargin < 4
        tol = 1e-6;
    end

    fa = func(a);
    fb = func(b);

    % 检查区间是否有效
    if fa * fb > 0
        tau = (a + b) / 2;
        return;
    end

    % 二分法迭代
    max_iter = 100;
    for iter = 1:max_iter
        c = (a + b) / 2;
        fc = func(c);

        if abs(fc) < tol || (b - a) / 2 < tol
            tau = c;
            return;
        end

        if fa * fc < 0
            b = c;
            fb = fc;
        else
            a = c;
            fa = fc;
        end
    end

    tau = (a + b) / 2;
end