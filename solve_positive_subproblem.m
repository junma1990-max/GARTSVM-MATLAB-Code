function [w, b, loss_history, tau] = solve_positive_subproblem(A, B, options)
% SOLVE_POSITIVE_SUBPROBLEM - 求解正类子问题 (论文Algorithm 1)
%
% 目标函数:
%   F(w,b) = (1/m1)*sum L_gen(A*w + e1*b - e1) + (C1/m2)*sum L_gen(-B*w - e2*b - e2) + (lambda/2)||w||^2
%
% 优化方法: 近端梯度下降 (Proximal Gradient Descent)
%   1. 梯度步: w^(k+1/2) = w^k - eta*grad_F(w^k, b^k)
%   2. 近端步: w^(k+1) = prox_{eta*lambda/2*||.||^2}(w^(k+1/2)) = w^(k+1/2)/(1+eta*lambda)
%
% Inputs:
%   A       - Positive class samples (m1 x n)
%   B       - Negative class samples (m2 x n)
%   options - Parameter structure
%
% Outputs:
%   w            - Weight vector
%   b            - Bias term
%   loss_history - Loss history
%   tau          - Adaptive threshold
%
% Author: Jun MA
% Date: 2025
%%
    [m1, n] = size(A);
    [m2, ~] = size(B);

    % 初始化参数
    w = zeros(n, 1);
    b = 0;

    % 提取参数
    alpha = options.alpha;
    beta = options.beta;
    theta = options.theta;
    p = options.p;
    C1 = options.C1;
    lambda = options.lambda;
    eta = options.eta;
    max_iter = options.max_iter;
    tol = options.tol;

    % 计算自适应阈值
    [~, ~, tau] = Lgen_loss_func(0, alpha, beta, theta, p);
    loss_history = zeros(max_iter, 1);

    e1 = ones(m1, 1);
    e2 = ones(m2, 1);

    % 近端梯度下降迭代
    for iter = 1:max_iter
        %% 1. 计算目标函数值 - Compute objective function
        z_intra = A * w + b * e1 - e1;
        [loss_intra, ~, ~] = Lgen_loss_func(z_intra, alpha, beta, theta, p);

        z_inter = -B * w - b * e2 - e2;
        [loss_inter, ~, ~] = Lgen_loss_func(z_inter, alpha, beta, theta, p);

        F = (1/m1) * sum(loss_intra) + (C1/m2) * sum(loss_inter) + (lambda/2) * (w' * w);
        loss_history(iter) = F;

        %% 2. 计算梯度 - Compute gradient (论文Equation 12-15)
        grad_w_intra = zeros(n, 1);
        grad_b_intra = 0;

        for i = 1:m1
            zi = z_intra(i);
            zi_abs = abs(zi);

            if zi_abs <= tau
                if p == 1
                    gi = alpha * sign(zi);
                else
                    gi = 2 * alpha * zi;
                end
            else
                gi = beta * theta * exp(-theta * zi_abs) * sign(zi);
            end

            grad_w_intra = grad_w_intra + gi * A(i, :)';
            grad_b_intra = grad_b_intra + gi;
        end

        grad_w_intra = grad_w_intra / m1;
        grad_b_intra = grad_b_intra / m1;

        grad_w_inter = zeros(n, 1);
        grad_b_inter = 0;

        for j = 1:m2
            zj = z_inter(j);
            zj_abs = abs(zj);

            if zj_abs <= tau
                if p == 1
                    gj = alpha * sign(zj);
                else
                    gj = 2 * alpha * zj;
                end
            else
                gj = beta * theta * exp(-theta * zj_abs) * sign(zj);
            end

            grad_w_inter = grad_w_inter - gj * B(j, :)';
            grad_b_inter = grad_b_inter - gj;
        end

        grad_w_inter = (C1/m2) * grad_w_inter;
        grad_b_inter = (C1/m2) * grad_b_inter;

        grad_w = grad_w_intra + grad_w_inter + lambda * w;
        grad_b = grad_b_intra + grad_b_inter;

        %% 3. 梯度下降步 - Gradient descent step
        w_half = w - eta * grad_w;
        b_new = b - eta * grad_b;

        %% 4. 近端算子 - Proximal operator
        w_new = w_half / (1 + eta * lambda);

        %% 5. 检查收敛 - Check convergence
        if iter > 1
            if abs(loss_history(iter) - loss_history(iter-1)) < tol
                if options.verbose
                    fprintf('  Positive subproblem converged at iteration %d\n', iter);
                end
                loss_history = loss_history(1:iter);
                break;
            end
        end

        w = w_new;
        b = b_new;
    end

    if iter == max_iter && options.verbose
        fprintf('  Positive subproblem reached max iterations %d\n', max_iter);
    end
end