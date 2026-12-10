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

%% LMS

errC2 = zeros(numSamples, numel(mu));   % row n+1 holds ||c_n||^2 (n = 0..Nit)
E = zeros(numSamples, numel(mu));   % Personal use, used for X - Ẑ. 
[R, p, wopt] = wienerPredictor(alpha, sigmaN2, L);

for k = 1:numel(mu)
    muk = mu(k);
    w = zeros(L, 1);      % every run starts from w_0 = 0
    
    for n = 1:numSamples
        Yn = Zp(n+L-1 : -1 : n);   % [Z_{n-1}; ...; Z_{n-L}], zeros before the record starts
        e = Z(n) - w.'*Yn;
        w = w + muk * e * Yn;
        c = w - wopt;
        errC2(n, k) = c.' * c;
        E(n, k) = e;
    end 
end

%% LMS: one plot per step size (same axis limits for easy comparison)
errdB = 10*log10(errC2 / norm(wopt)^2);         % coefficient error (10) in dB, one column per step size
nAxis = (1:numSamples).';

tailIdx = round(0.8*numSamples):numSamples;   % last 20% of the record = "after adaptation"
thr = -20;                                    % error level used to measure adaptation speed [dB]

figure; theme(gcf, 'light'); set(gcf, 'Color', 'w');
tl = tiledlayout('flow', 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, sprintf('LMS coefficient error, L = %d', L));
xlabel(tl, 'sample index n');
ylabel(tl, '$10\log_{10}\left(\|w_n-w^*\|^2/\|w^*\|^2\right)$ [dB]', 'Interpreter', 'latex');

smoothdB = movmean(errdB, [1999 0], 1);   % causal moving average over the last 2000 samples

for k = 1:numel(mu)
    nexttile; hold on; grid on;
    hRaw = plot(nAxis, errdB(:, k),    'Color', [0.35 0.50 0.75], 'LineWidth', 0.5);
    hSm  = plot(nAxis, smoothdB(:, k), 'Color', [0.05 0.05 0.05], 'LineWidth', 1.8);
    yline(0, 'k:');
    set(gca, 'XScale', 'log');
    ylim([-60 40]);
    xlim([1 numSamples]);
    title(sprintf('\\mu = %.2g   (%.3g \\mu_0)', mu(k), mu(k)/mu0));
    
    legend([hRaw hSm], {'raw error', 'moving average (2000 samples)'}, 'Location', 'southwest');
    
end
% Force light colors after plotting
for ax = findall(gcf, 'Type', 'axes')'
    set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', 'GridColor', [0.3 0.3 0.3]);
end

fprintf('\n===== LMS, L = %d =====\n', L);
fprintf('%-12s %-16s %-16s %-s\n', 'mu', 'final error [dB]', 'fluctuation [dB]', ['n to reach ' num2str(thr) ' dB']);
for k = 1:numel(mu)
    finalErr = mean(errdB(tailIdx, k));       % average level after adaptation
    fluct    = std(errdB(tailIdx, k));        % how much the error wanders after adaptation
    idx = find(smoothdB(:, k) < thr, 1);      % first sample where the smoothed error crosses the level
    if isempty(idx), nReach = 'never'; else, nReach = num2str(idx); end
    fprintf('%-12.3g %-16.2f %-16.2f %-s\n', mu(k), finalErr, fluct, nReach);
end

%% Listen: original signal first, then the prediction error for mu0/100 and mu0
P = 0.01;                                         % target playback power (louder than before)
beta = sqrt(P / mean(Z.^2));                      % same gain for everything
[~, listenK] = ismembertol([0.01*mu0, mu0], mu);  % positions of these two step sizes in the mu array

fprintf('Playing the original signal Z...\n');
sound(beta * Z, Fs);
pause(T + 1);

for k = listenK
    fprintf('Playing the error for mu = %.2g (%.3g mu0)...\n', mu(k), mu(k)/mu0);
    sound(beta * E(:, k), Fs);
    pause(T + 1);
end

%% Noise reduction after adaptation, compared with the optimal (Wiener) filter
NRtail = 10*log10( mean(Z(tailIdx).^2) ./ mean(E(tailIdx, :).^2, 1) );   % NR per step size over the last 20% [dB]
Jmin   = RZ_0 - p.' * wopt;                                              % minimal MSE for this L
NRopt  = 10*log10(RZ_0 / Jmin);                                          % NR of the optimal filter [dB]

fprintf('\n===== NR, L = %d  (optimal filter: %.3f dB) =====\n', L, NRopt);
fprintf('%-10s %-12s %-12s\n', 'mu/mu0', 'NR [dB]', 'gap [dB]');
for k = 1:numel(mu)
    fprintf('%-10.3g %-12.3f %-12.4f\n', mu(k)/mu0, NRtail(k), NRopt - NRtail(k));
end