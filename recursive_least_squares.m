%% Q1.4 - parameters and noise generation
clear; clc;

Fs = 48000;                 % sampling frequency [Hz]
T  = 15;                    % record length [sec], "a few seconds"
numSamples  = T * Fs;       % number of samples

% ask the user until the value is in its valid domain
alpha  = askNumber('alpha   (0 < alpha < 1)   [try 0.6-0.9]  : ', @(x) x > 0 && x < 1);
L      = askNumber('L       (positive integer)               : ', @(x) x >= 1 && x == round(x));
sigmaN2 = askNumber('sigma_N^2 (> 0)           [try 0.25-1]   : ', @(x) x > 0);

RZ_0 = sigmaN2 + 1/(1 - alpha^2);
mu0 = 0.05/(L*(RZ_0));
mu = [mu0/100, mu0/30, mu0/10, mu0, 10*mu0];

lambda = 0.999;
delta = RZ_0 * [0.01, 0.1, 1];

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
Zp = [zeros(L, 1); Z];   % L zeros in front, so Zp(n+L) = Z(n)

%% RLS algorithm 

errC2 = zeros(numSamples, numel(mu));   % row n+1 holds ||c_n||^2 (n = 0..Nit)
E = zeros(numSamples, numel(mu));   % Personal use, used for X - Ẑ. 
[R, p, wopt] = wienerPredictor(alpha, sigmaN2, L);

for l = 1:numel(delta)
    w = zeros(L, 1);
    P = eye(L) / delta(l);

    for n = 1:numSamples
        Yn = Zp(n+L-1 : -1 : n);
        
        e  = Z(n) - w.'*Yn;
        errC2(n, l) = norm(w - wopt)^2;
        E(n, l)     = e;

        PY = P * Yn;
        k  = PY / (lambda + Yn.'*PY);
        w  = w + k * e;
        P  = (P - k * PY.') / lambda;
        P  = (P + P.') / 2;           % keep P symmetric
    end
end 

%% RLS plots: one figure per quantity, one tile per delta (light theme, explicit colors)
M       = 2400;                                    % window for local power (50 ms at 48 kHz)
tailIdx = round(0.8*numSamples):numSamples;        % "after adaptation" part of the record
ink     = [0.10 0.10 0.10];                        % dark color for all text, axes and grid

% coefficient error in dB, relative to ||w*||^2
errdB    = 10*log10(errC2 / norm(wopt)^2);
smoothdB = movmean(errdB, [M-1 0], 1);             % moving average (trailing window)

% local noise reduction: local power of Z over local power of the error
pZ      = movmean(Z.^2, [M-1 0]);
pE      = movmean(E.^2, [M-1 0], 1);
localNR = 10*log10(pZ ./ pE);

% single-number NR after adaptation, and the optimal (Wiener) NR
NRtail = 10*log10( mean(Z(tailIdx).^2) ./ mean(E(tailIdx, :).^2, 1) );
Jmin   = RZ_0 - p.' * wopt;
NRopt  = 10*log10(RZ_0 / Jmin);

%% Figure 1: coefficient error
f1 = figure('Color', 'w');
try, theme(f1, 'light'); end %#ok<TRYNC>
tl = tiledlayout(f1, 'flow');
title(tl,  sprintf('RLS coefficient error, L = %d, \\lambda = %.3g', L, lambda), 'Color', ink);
xlabel(tl, 'sample index n', 'Color', ink);
ylabel(tl, '10log_{10}(||w_n - w^*||^2 / ||w^*||^2) [dB]', 'Color', ink);
for l = 1:numel(delta)
    ax = nexttile;
    hRaw = plot(ax, 1:numSamples, errdB(:, l),    'Color', [0.35 0.50 0.75], 'LineWidth', 0.5); hold(ax, 'on');
    hSm  = plot(ax, 1:numSamples, smoothdB(:, l), 'Color', ink,              'LineWidth', 1.8);
    yline(ax, 0, ':', 'Color', ink);
    set(ax, 'XScale', 'log', 'Color', 'w', 'XColor', ink, 'YColor', ink, ...
            'GridColor', ink, 'MinorGridColor', ink);
    xlim(ax, [1 numSamples]);  ylim(ax, [-60 40]);  grid(ax, 'on');
    title(ax, sprintf('\\delta = %.3g (%.3g R_Z[0])', delta(l), delta(l)/RZ_0), 'Color', ink);
    lg = legend(ax, [hRaw hSm], {'raw error', sprintf('moving average (%d samples)', M)}, ...
                    'Location', 'southwest');
    set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
end

%% Figure 2: local noise reduction
umNR = 10*log10( cumsum(Z.^2) ./ cumsum(E.^2, 1) );   % NR over samples 1..n

f2 = figure('Color', 'w');
try, theme(f2, 'light'); end %#ok<TRYNC>
tl = tiledlayout(f2, 'flow');
title(tl,  sprintf('RLS local noise reduction, L = %d, \\lambda = %.3g', L, lambda), 'Color', ink);
xlabel(tl, 'sample index n', 'Color', ink);
ylabel(tl, 'local NR [dB]', 'Color', ink);
for l = 1:numel(delta)
    ax = nexttile;
    hNR  = plot(ax, 1:numSamples, localNR(:, l), 'Color', ink, 'LineWidth', 1.2); hold(ax, 'on');
    
    hOpt = yline(ax, NRopt, '--', 'Color', [0.75 0.15 0.15], 'LineWidth', 1.2);
    yline(ax, 0, ':', 'Color', ink);
    set(ax, 'XScale', 'log', 'Color', 'w', 'XColor', ink, 'YColor', ink, ...
            'GridColor', ink, 'MinorGridColor', ink);
    xlim(ax, [1 numSamples]);  ylim(ax, [-10 5]);  grid(ax, 'on');
    title(ax, sprintf('\\delta = %.3g (%.3g R_Z[0]),  NR = %.3f dB', delta(l), delta(l)/RZ_0, NRtail(l)), 'Color', ink);
    lg = legend(ax, [hNR hOpt], {'local NR', 'optimal (Wiener)'}, 'Location', 'southeast');
    set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
end

%% Print the NR table
fprintf('\n===== RLS NR, L = %d, lambda = %.3g  (optimal: %.3f dB) =====\n', L, lambda, NRopt);
fprintf('%-12s %-12s %-12s\n', 'delta/RZ0', 'NR [dB]', 'gap [dB]');
for l = 1:numel(delta)
    fprintf('%-12.3g %-12.3f %-12.4f\n', delta(l)/RZ_0, NRtail(l), NRopt - NRtail(l));
end

%% ===== 4.2: lambda = 0.999 vs lambda = 1, with delta = R_Z[0] =====
close all
lambdas = [0.999, 1];
deltaFixed = RZ_0;
M       = 2400;                                  % local-power window (50 ms at 48 kHz)
tailIdx = round(0.8*numSamples):numSamples;
ink     = [0.10 0.10 0.10];
blue    = [0.35 0.50 0.75];

% --- run RLS for each lambda ---
errL = zeros(numSamples, numel(lambdas));        % ||c_n||^2
EL   = zeros(numSamples, numel(lambdas));        % prediction error e_n
for l = 1:numel(lambdas)
    lam = lambdas(l);
    w = zeros(L, 1);
    P = eye(L) / deltaFixed;
    for n = 1:numSamples
        Yn = Zp(n+L-1 : -1 : n);
        e  = Z(n) - w.'*Yn;
        errL(n, l) = norm(w - wopt)^2;
        EL(n, l)   = e;

        PY = P * Yn;
        k  = PY / (lam + Yn.'*PY);
        w  = w + k * e;
        P  = (P - k * PY.') / lam;
        P  = (P + P.') / 2;                      % keep P symmetric
    end
end

% --- computations ---
errdB    = 10*log10(errL / norm(wopt)^2);
smoothdB = movmean(errdB, [M-1 0], 1);
localNR  = 10*log10( movmean(Z.^2, [M-1 0]) ./ movmean(EL.^2, [M-1 0], 1) );
NRtail   = 10*log10( mean(Z(tailIdx).^2) ./ mean(EL(tailIdx, :).^2, 1) );
NRall    = 10*log10( mean(Z.^2) ./ mean(EL.^2, 1) );
NRopt    = 10*log10( RZ_0 / (RZ_0 - p.' * wopt) );

% --- Figure 1: coefficient error, one panel per lambda ---
f1 = figure('Color', 'w');  try, theme(f1, 'light'); end %#ok<TRYNC>
tl = tiledlayout(f1, 'flow');
title(tl,  sprintf('RLS coefficient error, L = %d, \\delta = R_Z[0]', L), 'Color', ink);
xlabel(tl, 'sample index n', 'Color', ink);
ylabel(tl, '10log_{10}(||w_n - w^*||^2 / ||w^*||^2) [dB]', 'Color', ink);
for l = 1:numel(lambdas)
    ax = nexttile;
    hRaw = plot(ax, 1:numSamples, errdB(:, l),    'Color', blue, 'LineWidth', 0.5); hold(ax, 'on');
    hSm  = plot(ax, 1:numSamples, smoothdB(:, l), 'Color', ink,  'LineWidth', 1.8);
    yline(ax, 0, ':', 'Color', ink);
    set(ax, 'XScale', 'log', 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink, 'MinorGridColor', ink);
    xlim(ax, [1 numSamples]);  ylim(ax, [-60 40]);  grid(ax, 'on');
    title(ax, sprintf('\\lambda = %.4g', lambdas(l)), 'Color', ink);
    lg = legend(ax, [hRaw hSm], {'raw error', sprintf('moving average (%d samples)', M)}, 'Location', 'southwest');
    set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
end

% --- Figure 2: local noise reduction, one panel per lambda ---
f2 = figure('Color', 'w');  try, theme(f2, 'light'); end %#ok<TRYNC>
tl = tiledlayout(f2, 'flow');
title(tl,  sprintf('RLS local noise reduction, L = %d, \\delta = R_Z[0]', L), 'Color', ink);
xlabel(tl, 'sample index n', 'Color', ink);
ylabel(tl, 'local NR [dB]', 'Color', ink);
for l = 1:numel(lambdas)
    ax = nexttile;
    hNR  = plot(ax, 1:numSamples, localNR(:, l), 'Color', ink, 'LineWidth', 1.2); hold(ax, 'on');
    hOpt = yline(ax, NRopt, '--', 'Color', [0.75 0.15 0.15], 'LineWidth', 1.2);
    yline(ax, 0, ':', 'Color', ink);
    set(ax, 'XScale', 'log', 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink, 'MinorGridColor', ink);
    xlim(ax, [1 numSamples]);  ylim(ax, [-10 5]);  grid(ax, 'on');
    title(ax, sprintf('\\lambda = %.4g,  NR = %.3f dB', lambdas(l), NRtail(l)), 'Color', ink);
    lg = legend(ax, [hNR hOpt], {sprintf('local (%d samples)', M), 'optimal (Wiener)'}, 'Location', 'southeast');
    set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
end

% --- NR table ---
fprintf('\n===== RLS NR, L = %d, delta = R_Z[0]  (optimal: %.3f dB) =====\n', L, NRopt);
fprintf('%-10s %-14s %-14s %-12s\n', 'lambda', 'NR tail [dB]', 'NR all [dB]', 'gap [dB]');
for l = 1:numel(lambdas)
    fprintf('%-10.4g %-14.4f %-14.4f %-12.4f\n', lambdas(l), NRtail(l), NRall(l), NRopt - NRtail(l));
end