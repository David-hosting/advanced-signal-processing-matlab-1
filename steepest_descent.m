%% Q1.4 - parameters and noise generation
clear; clc;

Fs = 48000;                 % sampling frequency [Hz]
T  = 15;                    % record length [sec], "a few seconds"
numSamples  = T * Fs;       % number of samples

% ask the user until the value is in its valid domain
alpha  = askNumber('alpha   (0 < alpha < 1)   [try 0.6-0.9]  : ', @(x) x > 0 && x < 1);
L      = askNumber('L       (positive integer)               : ', @(x) x >= 1 && x == round(x));
sigmaN2 = askNumber('sigma_N^2 (> 0)           [try 0.25-1]   : ', @(x) x > 0);

%% Random objects (fixed seed -> same realization in Q1, Q3, Q4)
rng(1);
G = randn(numSamples-1, 1);               % innovation G_n ~ N(0,1)
N = sqrt(sigmaN2) * randn(numSamples, 1);  % measurement noise N_n ~ N(0, sigma_N^2)

%% AR(1) Proccess Z[n] 
% zt0 : initial state Z~_0
Zt0 = sqrt(1/(1-alpha^2)) * randn();
% zt  : the AR(1) process Z~_n
Zt = filter(1, [1 -alpha], [Zt0; G]);   % length numSamples, starts with Z~_0
% z   : the observed process Z_n
Z = Zt + N;

%% Computing R, p, w* for future reference
[R, p, wopt] = wienerPredictor(alpha, sigmaN2, L);

%% Eigen-decomposition of R
[Q, Lam] = eig(R);                            % Q: eigenvectors (columns), Lam: diagonal matrix
[lambda, idx] = sort(diag(Lam), 'descend');   % eigenvalues as a column vector, largest first
Q = Q(:, idx);                                % reorder eigenvectors to match
lambdaMax = lambda(1);
lambdaMin = lambda(end);
kappa = lambdaMax / lambdaMin;                % eigenvalue spread

%% Print summary
fprintf('\n===== Eigen-decomposition of R (L = %d) =====\n', L);
fprintf('lambda_max = %.4f\n', lambdaMax);
fprintf('lambda_min = %.4f\n', lambdaMin);
fprintf('kappa      = %.2f\n', kappa);
fprintf('sanity     = %.1e  (||R - Q*Lam*Q''||, should be ~0)\n', norm(R - Q*diag(lambda)*Q'));

fprintf('\n--- Eigenvalues ---\n');
disp(table((1:L).', lambda, 'VariableNames', {'i', 'lambda_i'}));

fprintf('--- Eigenvectors (column i = q_i) ---\n');
disp(array2table(Q, 'VariableNames', compose('q%d', 1:L), ...
                    'RowNames',      compose('tap%d', 1:L)));

%% Choosign steps, and iterating to create w_n
mu_crit = 2/lambdaMax;
mu_opt = 2/(lambdaMax + lambdaMin);
mu = [0.5*mu_crit, 0.95*mu_crit, 1.05*mu_crit, mu_opt];

Nit = 500;                          % number of iterations
errC2 = zeros(Nit + 1, numel(mu));   % row n+1 holds ||c_n||^2 (n = 0..Nit)


for k = 1:numel(mu)
    muk = mu(k);          % current step size
    w = zeros(L, 1);      % every run starts from w_0 = 0

    for epoch = 0:Nit
        c = w - wopt;
        norm_c = norm(c); 
        norm_c2 = norm_c^2;
        errC2(epoch + 1, k) = norm_c2;
        w = w + muk * (p - R*w);
    end 
end

%% Normalized squared weight error in dB
errdB = 10*log10(errC2 / norm(wopt)^2);   % each column is one step size
nAxis = 0:Nit;                            % iteration index, starting at n = 0

figure; theme(gcf, 'light'); set(gcf, 'Color', 'w');
colors = [0.10 0.25 0.55;    % dark blue
          0.10 0.45 0.20;    % dark green
          0.70 0.15 0.10;    % dark red
          0.45 0.20 0.55];   % dark purple
hold on;
for k = 1:numel(mu)
    plot(nAxis, errdB(:, k), 'Color', colors(k, :), 'LineWidth', 1.5);
end
hold off; grid on;

xlabel('epoch n');
ylabel('$10\log_{10}\left(\|c_n\|^2 / \|w^*\|^2\right)$ [dB]', 'Interpreter', 'latex');
title('Steepest descent: normalized squared weight error');
legend({'0.5\,\mu_{crit}', '0.95\,\mu_{crit}', '1.05\,\mu_{crit}', '\mu_{opt}'}, ...
       'Location', 'best');

% Force light colors after plotting
ax = gca;
set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'GridColor', [0.3 0.3 0.3]);