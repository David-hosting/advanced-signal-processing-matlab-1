%% Q1.4 - parameters and noise generation
clear; clc;

Fs = 48000;                 % sampling frequency [Hz]
T  = 15;                    % record length [sec], "a few seconds"
numSamples  = T * Fs;       % number of samples

% ask the user until the value is in its valid domain
alpha  = askNumber('alpha   (0 < alpha < 1)   [try 0.6-0.9]  : ', @(x) x > 0 && x < 1);
% L      = askNumber('L       (positive integer)               : ', @(x) x >= 1 && x == round(x));
Ls = [1 2 4 8];                        % filter orders to explore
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
%% First and second moments       
% Empirical Mean
EZ  = mean(Z); % Should approach 0.
% empirical 2nd Moment 
EZ2 = mean(Z.^2); % Should approach (1 - α^2)^-1 + σ_N^2
%% Q1.4(a) - empirical vs theoretical moments of Z[n]

n = (1:numSamples).';                 % sample counts, column

meanRunning = cumsum(Z)    ./ n;      % mean of the first n samples
m2Running   = cumsum(Z.^2) ./ n;      % 2nd moment of the first n samples

meanTheory = 0;                                  % E[Z_n]
m2Theory   = 1/(1-alpha^2) + sigmaN2;            % E[Z_n^2] = R_Z[0]

figure(1);
theme(gcf, 'light');
set(gcf, 'Color', 'w');
for ax = findall(gcf, 'Type', 'axes').'
    ax.Color     = 'w';        % axes background
    ax.XColor    = 'k';        % axis lines and tick labels
    ax.YColor    = 'k';
    ax.GridColor = [0.15 0.15 0.15];
    ax.Title.Color = 'k';
    ax.XLabel.Color = 'k';
    ax.YLabel.Color = 'k';
end
for lg = findall(gcf, 'Type', 'legend').'
    lg.Color     = 'w';
    lg.TextColor = 'k';
    lg.EdgeColor = 'k';
end

subplot(2,1,1);
semilogx(n, meanRunning, 'b'); hold on
yline(meanTheory, 'b--');
ylim([-0.5 0.5]);                 % zoom around 0
ylabel('mean'); grid on
title('1st and 2nd Empirical Moments of Z[n]');
legend('empirical', 'theory', 'Location', 'best');

subplot(2,1,2);
semilogx(n, m2Running, 'r'); hold on
yline(m2Theory, 'r--');
ylim([m2Theory-1, m2Theory+1]);   % zoom around the theory
xlabel('sample - n'); ylabel('2nd moment'); grid on
legend('empirical', 'theory', 'Location', 'best');

%% Final values for the comparison table
fprintf('mean:  empirical = %.4f, theory = %.4f\n', meanRunning(end), meanTheory);
fprintf('2nd m: empirical = %.4f, theory = %.4f\n', m2Running(end),   m2Theory);

%% Finding matching pair (β, P)
P     = 0.001;
beta  = sqrt(P/EZ2);
Zplay = beta * Z;
% sound(Zplay, Fs);
% sound(Zplay(1:Fs), Fs);    % only 1 second as a test - SAFTY NET FOR MY EARS
% max(abs(Zplay))

%% The effect of L on w* and Jmin
Wopt = cell(size(Ls));                 % weights differ in length -> cell array
Jmin = zeros(size(Ls));

for k = 1:numel(Ls)
    [R, p, w] = wienerPredictor(alpha, sigmaN2, Ls(k));
    Wopt{k} = w;
    Jmin(k) = (1/(1-alpha^2) + sigmaN2) - p.' * w;   % theoretical MSE
end

Wpad = zeros(numel(Ls), max(Ls));
for k = 1:numel(Ls)
    Wpad(k, 1:Ls(k)) = Wopt{k}.';
end
T = array2table(Wpad, 'RowNames', "L=" + string(Ls));
disp(T)

T = table(Ls(:), Jmin(:), 'VariableNames', {'L', 'Jmin'});
disp(T)

%% Z estimator claculations (Ẑ) 
Lmax = max(Ls);
W = zeros(Lmax, numel(Ls));          % column k holds the weights of Ls(k), zero-padded
E = zeros(numSamples, numel(Ls));    % column k = error signal of Ls(k)

for k = 1:numel(Ls)
    W(1:Ls(k), k) = Wopt{k};         % fill the first Ls(k) rows, the rest stay 0
    Zest = filter([0; W(:,k)], [1], Z);
    e = Z - Zest;
    E(:,k) = e;  
end

% Amplitudes of original signal and estimations as a function of time
% (samples) 
ks = [1 numel(Ls)];                              % show the smallest and the largest L

figure;
theme(gcf, 'light');
set(gcf, 'Color', 'w');

for i = 1:numel(ks)
    k = ks(i);
    Zhat = Z - E(:,k);                           % recover the prediction from the stored error

    subplot(1,2,i); hold on; grid on;
    histogram2(Zhat, Z, 150, 'DisplayStyle', 'tile', 'ShowEmptyBins', 'off');   % density of points
    lim = max(abs(Z)) * 1.05;
    plot([-lim lim], [-lim lim], 'k--', 'LineWidth', 1.2);   % ideal line y = x
    axis equal; xlim([-lim lim]); ylim([-lim lim]);
    xlabel('prediction  $\hat{Z}_n$', 'Interpreter', 'latex');
    ylabel('actual  $Z_n$', 'Interpreter', 'latex');
    title(sprintf('L = %d', Ls(k)));
    colorbar;
end

% force light colors after everything is drawn
for ax = findall(gcf, 'Type', 'axes').'
    ax.Color = 'w';  ax.XColor = 'k';  ax.YColor = 'k';
    ax.GridColor = [0.15 0.15 0.15];
    ax.Title.Color = 'k';  ax.XLabel.Color = 'k';  ax.YLabel.Color = 'k';
end

% Running MSE of the prediction error vs theoretical Jmin
mseRunning = cumsum(E.^2) ./ n;                  % column k = running MSE of Ls(k)

figure;
theme(gcf, 'light');
set(gcf, 'Color', 'w');
hold on; grid on;

darkColors = [0.00 0.20 0.60;     % dark blue
              0.75 0.10 0.10;     % dark red
              0.00 0.45 0.20;     % dark green
              0.45 0.10 0.55;     % dark purple
              0.60 0.35 0.00;     % dark orange-brown
              0.00 0.00 0.00];    % black
colors = darkColors(1:numel(Ls), :);
for k = 1:numel(Ls)
    plot(n, mseRunning(:,k), 'Color', colors(k,:), ...
        'DisplayName', sprintf('empirical, L=%d', Ls(k)));
    yline(Jmin(k), '--', 'Color', colors(k,:), 'HandleVisibility', 'off');   % theory
end
set(gca, 'XScale', 'log');                       % log axis for the sample index
xlabel('sample - n'); ylabel('running MSE');
title('Running average of e_n^2 vs theoretical J_{min}');
legend('Location', 'best');

% force light colors after everything is drawn
for ax = findall(gcf, 'Type', 'axes').'
    ax.Color = 'w';  ax.XColor = 'k';  ax.YColor = 'k';
    ax.GridColor = [0.15 0.15 0.15];
    ax.Title.Color = 'k';  ax.XLabel.Color = 'k';  ax.YLabel.Color = 'k';
end
for lg = findall(gcf, 'Type', 'legend').'
    lg.Color = 'w';  lg.TextColor = 'k';  lg.EdgeColor = 'k';
end

mean(E.^2);
%% Listening test: original vs residuals, same gain beta for everything 
%  Analysis of e[n] - is the the noise cancles out? 
seg = 1:3*Fs;                                   % first 3 seconds only
dur = numel(seg)/Fs;                            % playback length [sec]

fprintf('Playing original Z...\n');
sound(beta * Z(seg), Fs);
pause(dur + 1);

for k = 1:numel(Ls)
    fprintf('Playing residual e, L = %d...\n', Ls(k));
    sound(beta * E(seg,k), Fs);                 % same beta as the original
    pause(dur + 1);
end

%% NR [dB] vs filter order L
mseEmp = mean(E.^2).';                          % empirical MSE per L (column)
NRemp  = 10*log10(EZ2 ./ mseEmp);               % empirical noise reduction [dB]
NRth   = 10*log10(m2Theory ./ Jmin(:));         % theoretical noise reduction [dB]

figure; theme(gcf, 'light'); set(gcf, 'Color', 'w');
plot(Ls, NRemp, '-o', 'Color', [0 0.2 0.6], 'LineWidth', 1.5, 'MarkerFaceColor', [0 0.2 0.6], ...
    'DisplayName', 'empirical'); hold on; grid on;
plot(Ls, NRth, '--s', 'Color', [0.75 0.1 0.1], 'LineWidth', 1.5, ...
    'DisplayName', 'theory');
xlabel('L'); ylabel('NR [dB]');
title('Noise reduction vs filter order');
legend('Location', 'best');
for ax = findall(gcf, 'Type', 'axes').'
    ax.Color = 'w';  ax.XColor = 'k';  ax.YColor = 'k';  ax.GridColor = [0.15 0.15 0.15];
    ax.Title.Color = 'k';  ax.XLabel.Color = 'k';  ax.YLabel.Color = 'k';
end
for lg = findall(gcf, 'Type', 'legend').'
    lg.Color = 'w';  lg.TextColor = 'k';  lg.EdgeColor = 'k';
end
fprintf('L = %d:  NR = %.2f dB\n', [Ls; 10*log10(EZ2 ./ mean(E.^2))]);
fprintf('L = %d:  MSE = %.4f,  NR = %.2f dB\n', [Ls; mean(E.^2); 10*log10(EZ2 ./ mean(E.^2))]);

%% Local function (must stay at the end of the file)
function x = askNumber(prompt, isValid)
    while true
        x = input(prompt);
        if isnumeric(x) && isscalar(x) && isreal(x) && isValid(x)
            return
        end
        disp('Invalid value, try again.');
    end
end