function [model, labels, scores] = GARTSVM_main(A, B, X_test, options)
% GARTSVM_MAIN - Generalized Adaptive Robust Twin Support Vector Machine
%
% Mathematical formulation (Paper Equation 11):
%   Positive class problem:
%     min_{w1,b1} (1/m1)*sum L_gen(A*w1 + e1*b1 - e1) + (C1/m2)*sum L_gen(-B*w1 - e2*b1 - e2) + (lambda/2)||w1||^2
%
%   Negative class problem:
%     min_{w2,b2} (1/m2)*sum L_gen(-B*w2 - e2*b2 + e2) + (C2/m1)*sum L_gen(A*w2 + e1*b2 + e1) + (lambda/2)||w2||^2
%
%   where L_gen(z) = min{alpha*|z|^p, beta*(1-e^(-theta*|z|))}
%
% Inputs:
%   A       - Positive class samples (m1 x n)
%   B       - Negative class samples (m2 x n)
%   X_test  - Test samples (m x n), optional
%   options - Parameter structure, optional
%     .alpha      - Polynomial loss coefficient (default 0.5)
%     .beta       - Exponential loss coefficient (default 0.5)
%     .theta      - Exponential decay rate (default 0.5)
%     .p          - Polynomial order {1, 2} (default 2)
%     .C1         - Positive class penalty (default 1.0)
%     .C2         - Negative class penalty (default 1.0)
%     .lambda     - L2 regularization (default 0.01)
%     .eta        - Learning rate (default 0.01)
%     .max_iter   - Maximum iterations (default 1000)
%     .tol        - Convergence tolerance (default 1e-4)
%     .verbose    - Display information (default 1)
%
% Outputs:
%   model  - Trained model structure
%   labels - Predicted labels (if X_test provided)
%   scores - Decision scores (if X_test provided)
%
% Author: Jun MA
% Date: 2025

    %% Default parameters
    if nargin < 3
        X_test = [];
    end
    if nargin < 4
        options = struct();
    end

    % Loss function parameters
    if ~isfield(options, 'alpha'), options.alpha = 0.5; end
    if ~isfield(options, 'beta'), options.beta = 0.5; end
    if ~isfield(options, 'theta'), options.theta = 0.5; end
    if ~isfield(options, 'p'), options.p = 2; end

    % Penalty parameters
    if ~isfield(options, 'C1'), options.C1 = 1.0; end
    if ~isfield(options, 'C2'), options.C2 = 1.0; end
    if ~isfield(options, 'lambda'), options.lambda = 0.01; end

    % Optimization parameters
    if ~isfield(options, 'eta'), options.eta = 0.01; end
    if ~isfield(options, 'max_iter'), options.max_iter = 1000; end
    if ~isfield(options, 'tol'), options.tol = 1e-4; end
    if ~isfield(options, 'verbose'), options.verbose = 1; end

    %% Data information
    [m1, n] = size(A);
    [m2, ~] = size(B);

    if options.verbose
        fprintf('========================================\n');
        fprintf('   GARTSVM Training\n');
        fprintf('========================================\n');
        fprintf('Positive samples: %d, Negative samples: %d\n', m1, m2);
        fprintf('Feature dimension: %d\n', n);
        fprintf('Loss parameters: alpha=%.2f, beta=%.2f, theta=%.2f, p=%d\n', ...
            options.alpha, options.beta, options.theta, options.p);
        fprintf('Penalty parameters: C1=%.2f, C2=%.2f, lambda=%.4f\n', ...
            options.C1, options.C2, options.lambda);
        fprintf('Optimization: eta=%.4f, max_iter=%d\n\n', options.eta, options.max_iter);
    end

    %% Solve positive class subproblem
    if options.verbose
        fprintf('Solving positive class subproblem (w1, b1)...\n');
    end
    [w1, b1, loss_history1, tau1] = solve_positive_subproblem(A, B, options);

    %% Solve negative class subproblem
    if options.verbose
        fprintf('Solving negative class subproblem (w2, b2)...\n');
    end
    [w2, b2, loss_history2, tau2] = solve_negative_subproblem(A, B, options);

    %% Build model
    model = struct();
    model.w1 = w1;
    model.b1 = b1;
    model.w2 = w2;
    model.b2 = b2;
    model.alpha = options.alpha;
    model.beta = options.beta;
    model.theta = options.theta;
    model.p = options.p;
    model.tau1 = tau1;
    model.tau2 = tau2;
    model.loss_history1 = loss_history1;
    model.loss_history2 = loss_history2;
    model.options = options;

    if options.verbose
        fprintf('\nTraining completed!\n');
        fprintf('Positive hyperplane: ||w1||=%.4f, b1=%.4f, tau1=%.4f\n', norm(w1), b1, tau1);
        fprintf('Negative hyperplane: ||w2||=%.4f, b2=%.4f, tau2=%.4f\n', norm(w2), b2, tau2);
        fprintf('========================================\n\n');
    end

    %% Prediction
    if ~isempty(X_test)
        [labels, scores] = GARTSVM_predict_func(X_test, model);
    else
        labels = [];
        scores = [];
    end
end