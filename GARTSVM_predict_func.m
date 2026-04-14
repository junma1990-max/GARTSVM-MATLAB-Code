function [labels, scores] = GARTSVM_predict_func(X, model)
% GARTSVM_PREDICT_FUNC - GARTSVM预测函数
%
% 决策规则:
%   对于测试样本 x:
%     d1(x) = |x*w1 + b1| / ||w1||  (到正类超平面的距离)
%     d2(x) = |x*w2 + b2| / ||w2||  (到负类超平面的距离)
%
%     if d1(x) < d2(x): 预测为正类 (+1)
%     else:             预测为负类 (-1)
%
% Inputs:
%   X     - Test samples (m x n)
%   model - Trained GARTSVM model
%     .w1, .b1 - Positive hyperplane parameters
%     .w2, .b2 - Negative hyperplane parameters
%
% Outputs:
%   labels - Predicted labels (m x 1), values +1 or -1
%   scores - Decision scores structure
%     .d1       - Distance to positive hyperplane
%     .d2       - Distance to negative hyperplane
%     .f1       - Positive decision function value (x*w1 + b1)
%     .f2       - Negative decision function value (x*w2 + b2)
%     .decision - Combined decision score (d2 - d1)
%
% Author: Jun MA
% Date: 2025

    %% 提取模型参数
    w1 = model.w1;
    b1 = model.b1;
    w2 = model.w2;
    b2 = model.b2;

    %% 计算决策函数值 - Compute decision function values
    % 正类超平面: w1'*x + b1 = 0
    f1 = X * w1 + b1;

    % 负类超平面: w2'*x + b2 = 0
    f2 = X * w2 + b2;

    %% 计算到超平面的距离 - Compute distances to hyperplanes
    % 点到超平面的距离公式: d = |w'*x + b| / ||w||
    norm_w1 = norm(w1);
    norm_w2 = norm(w2);

    % 避免除零
    if norm_w1 < 1e-10
        norm_w1 = 1;
    end
    if norm_w2 < 1e-10
        norm_w2 = 1;
    end

    % 到正类超平面的距离
    d1 = abs(f1) / norm_w1;

    % 到负类超平面的距离
    d2 = abs(f2) / norm_w2;

    %% 决策规则 - Decision rule
    % 样本被分配到距离更近的超平面所代表的类别
    decision = d2 - d1;

    % 预测标签
    labels = sign(decision);

    % 处理零值情况 (赋予正类)
    labels(labels == 0) = 1;

    %% 输出分数 - Output scores
    if nargout >= 2
        scores.d1 = d1;
        scores.d2 = d2;
        scores.f1 = f1;
        scores.f2 = f2;
        scores.decision = decision;
    end
end