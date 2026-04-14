function [loss, grad, tau] = Lgen_loss_func(z, alpha, beta, theta, p)
% LGEN_LOSS_FUNC - 广义自适应鲁棒损失函数
%
% 实现论文中的广义自适应鲁棒损失:
%   L_gen(z) = min{alpha*|z|^p, beta*(1-e^(-theta*|z|))}
%
% 该损失函数具有双重机制:
%   - 当 |z| <= tau 时: 使用多项式损失 alpha*|z|^p (对内点精确拟合)
%   - 当 |z| > tau 时: 使用指数饱和损失 beta*(1-e^(-theta*|z|)) (对外点鲁棒)
%
% 自适应阈值 tau 由以下方程确定:
%   alpha*tau^p = beta*(1 - e^(-theta*tau))
%
% Inputs:
%   z     - Error values (scalar or vector)
%   alpha - Polynomial term coefficient (alpha >= 0)
%   beta  - Exponential term coefficient (beta >= 0)
%   theta - Exponential decay rate (theta >= 0)
%   p     - Polynomial order {1, 2}
%
% Outputs:
%   loss - Loss values
%   grad - Gradient values
%   tau  - Adaptive threshold
%
% Author: Jun MA
% Date: 2025
%%
    if nargin < 5
        p = 2;
    end

    if alpha < 0 || beta < 0 || theta < 0
        error('Parameters must be non-negative: alpha, beta, theta >= 0');
    end

    if ~ismember(p, [1, 2])
        error('Polynomial order must be 1 or 2');
    end

    %% 计算自适应阈值 tau - Compute adaptive threshold tau
    % 求解方程: alpha*tau^p = beta*(1 - e^(-theta*tau))
    if alpha > 0 && beta > 0 && theta > 0
        tau_func = @(t) alpha * t^p - beta * (1 - exp(-theta * t));

        try
            tau = fzero(tau_func, [1e-6, 100]);
        catch
            tau = bisection_solve(tau_func, 1e-6, 100);
        end
    else
        if alpha == 0
            tau = 0;
        elseif beta == 0 || theta == 0
            tau = inf;
        else
            tau = 1;
        end
    end

    %% 计算损失值 - Compute loss value
    z_abs = abs(z);
    loss_poly = alpha * z_abs.^p;
    loss_exp = beta * (1 - exp(-theta * z_abs));
    loss = min(loss_poly, loss_exp);

    %% 计算梯度 - Compute gradient
    if nargout >= 2
        grad = zeros(size(z));

        % 根据阈值判断使用哪个损失项的梯度
        for i = 1:numel(z)
            if z_abs(i) <= tau
                % 使用多项式项的梯度
                if p == 1
                    grad(i) = alpha * sign(z(i));
                elseif p == 2
                    grad(i) = 2 * alpha * z(i);
                end
            else
                % 使用指数项的梯度
                grad(i) = beta * theta * exp(-theta * z_abs(i)) * sign(z(i));
            end
        end
    end
end