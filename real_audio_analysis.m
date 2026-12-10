%% Q5. Parameters and Settings:
Fs = 48000;                 % sampling frequency [Hz]
files = {'airplane.wav', 'cafe.wav', 'city.wav', 'vacuumcleaner.wav'};

initial_segment = 2;
sweep_seconds = 10;

L = [1 2 4 8 16 32]; % Sweep values to estimate saturation

L_lms           = 4;
mults           = [0.01 0.03 0.1 0.3 1 3 10];     % multipliers of mu_0
mult_lms = 1;

L_rls = 32;
lams  = [0.9 0.99 0.999 0.9999 1];
lam = 0.999;
nf = numel(files);

%% Run LMS & RLS and save the data

% Find optimal Length recording for 
for f = 1:numel(files)
    [Z, Fs] = audioread(files{f});
    Z = Z(:,1);
    % ... run LMS, RLS, benchmark, plots, NR ...

    sweep_len     = min(numel(Z), round(Fs*sweep_seconds));
    Zsweep        = Z(1:sweep_len);

    Zinit = Z(1 : round(Fs*initial_segment));
    RZ_0  = mean(Zinit.^2);

    E_lms  = zeros(sweep_len, numel(L));     % LMS prediction error, one column per L
    E_rls  = zeros(sweep_len, numel(L));     % RLS prediction error, one column per L

    for k = 1:numel(L)
        Lk = L(k);

        mu_0 = 0.05/(Lk * RZ_0);
        delta = 0.1 * RZ_0;
        lambda = 0.999;

        e_lms = lmsRun(Zsweep, Lk, mu_0);
        e_rls = rlsRun(Zsweep, Lk, lambda, delta);

        E_lms(:,k) = e_lms;
        E_rls(:,k) = e_rls;
    end

    % Show the prediction error for every L, with play buttons
    t        = (0:sweep_len-1).' / Fs;
    ink      = [0.10 0.10 0.10];
    gray     = [0.75 0.75 0.78];
    col      = {[0.10 0.45 0.75], [0.80 0.30 0.10]};
    algName  = {'LMS', 'RLS'};
    Eall     = {E_lms, E_rls};
    yl       = 1.05 * max(abs(Zsweep));          % same y-range everywhere
    playGain = 0.3 / max(abs(Zsweep));           % same attenuation for Z and all errors (peak of Z at 0.3)
    
    for a = 1:2
        fg = figure('Color', 'w');  try, theme(fg, 'light'); end %#ok<TRYNC>
        tl = tiledlayout(fg, 'flow');
        title(tl,  sprintf('%s: %s prediction error for every L', files{f}, algName{a}), 'Color', ink, 'Interpreter', 'none');
        xlabel(tl, 'time [s]', 'Color', ink);
        ylabel(tl, 'amplitude', 'Color', ink);
        axs = gobjects(1, numel(L));
        for k = 1:numel(L)
            ax = nexttile;  axs(k) = ax;  hold(ax, 'on');
            hZ = plot(ax, t, Zsweep,        'Color', gray,   'LineWidth', 0.5);
            hE = plot(ax, t, Eall{a}(:, k), 'Color', col{a}, 'LineWidth', 0.5);
            set(ax, 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink);
            grid(ax, 'on');  xlim(ax, [0 t(end)]);  ylim(ax, [-yl yl]);
            title(ax, sprintf('L = %d', L(k)), 'Color', ink);
            if k == 1
                lg = legend(ax, [hZ hE], {'original Z_n', 'error e_n'}, 'Location', 'northeast');
                set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
            end
        end
    
        drawnow;                                  % let the layout settle before placing the buttons
        for k = 1:numel(L)
            p = axs(k).Position;                  % normalized position of this tile
            uicontrol(fg, 'Style', 'pushbutton', 'String', 'play Z', 'Units', 'normalized', ...
                      'Position', [p(1)+p(3)-0.16, p(2)+p(4)+0.003, 0.07, 0.03], ...
                      'Callback', @(~,~) playSig(Zsweep, playGain, Fs));
            uicontrol(fg, 'Style', 'pushbutton', 'String', 'play e', 'Units', 'normalized', ...
                      'Position', [p(1)+p(3)-0.08, p(2)+p(4)+0.003, 0.07, 0.03], ...
                      'Callback', @(~,~) playSig(Eall{a}(:, k), playGain, Fs));
        end
        uicontrol(fg, 'Style', 'pushbutton', 'String', 'stop', 'Units', 'normalized', ...
                  'Position', [0.01 0.01 0.06 0.03], 'Callback', @(~,~) stopSig());
    end
end

%% Fixed L, sweep for LMS step size:
NR_all = zeros(numel(mults), numel(files));       % NR [dB] per multiplier and recording
NR_ben = zeros(1, numel(files));                  % benchmark NR per recording

for f = 1:numel(files)
    [Z, Fs]   = audioread(files{f});
    Z         = Z(:, 1);
    RZ_0      = mean(Z(1 : round(Fs*initial_segment)).^2);
    sweep_len = min(numel(Z), round(Fs*sweep_seconds));
    Zsweep    = Z(1:sweep_len);
    mu_0      = 0.05 / (L_lms * RZ_0);
    tailIdx   = round(0.8*sweep_len):sweep_len;   % same interval for all runs
    NRfun     = @(e) 10*log10( mean(Zsweep(tailIdx).^2) / mean(e(tailIdx).^2) );

    for j = 1:numel(mults)
        NR_all(j, f) = NRfun( lmsRun(Zsweep, L_lms, mults(j) * mu_0) );
    end
    NR_ben(f) = NRfun( Zsweep - [0; Zsweep(1:end-1)] );   % previous-sample predictor
end

% Print: NR table and the best step size per recording
names = strrep(files, '.wav', '');
fprintf('\n===== LMS, L = %d: NR [dB] versus mu/mu0 =====\n', L_lms);
fprintf('%-10s', 'mu/mu0');  fprintf('%-16s', names{:});  fprintf('\n');
for j = 1:numel(mults)
    fprintf('%-10.3g', mults(j));  fprintf('%-16.3f', NR_all(j, :));  fprintf('\n');
end
fprintf('%-10s', 'benchmark');  fprintf('%-16.3f', NR_ben);  fprintf('\n');

[bestNR, bestIdx] = max(NR_all, [], 1);
fprintf('\n%-18s %-12s %-10s %-12s\n', 'recording', 'best mu/mu0', 'NR [dB]', 'gain [dB]');
for f = 1:numel(files)
    fprintf('%-18s %-12.3g %-10.3f %-12.3f\n', names{f}, mults(bestIdx(f)), bestNR(f), bestNR(f) - NR_ben(f));
end

% Figure: NR versus step size, one panel per recording
ink = [0.10 0.10 0.10];
fg = figure('Color', 'w');  try, theme(fg, 'light'); end %#ok<TRYNC>
tl = tiledlayout(fg, 2, 2);
title(tl,  sprintf('LMS noise reduction versus step size, L = %d', L_lms), 'Color', ink);
xlabel(tl, '\mu / \mu_0', 'Color', ink);
ylabel(tl, 'NR [dB]', 'Color', ink);
for f = 1:numel(files)
    ax = nexttile;  hold(ax, 'on');
    h1 = plot(ax, mults, NR_all(:, f), '-o', 'Color', [0.10 0.45 0.75], 'LineWidth', 1.6);
    h2 = plot(ax, mults(bestIdx(f)), bestNR(f), 'p', 'MarkerSize', 12, ...
              'MarkerFaceColor', [0.80 0.30 0.10], 'MarkerEdgeColor', ink);
    h3 = yline(ax, NR_ben(f), '--', 'Color', ink, 'LineWidth', 1.2);
    set(ax, 'XScale', 'log', 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink);
    grid(ax, 'on');  xticks(ax, mults);
    title(ax, files{f}, 'Color', ink, 'Interpreter', 'none');
    if f == 1
        lg = legend(ax, [h1 h2 h3], {'LMS', 'best', 'benchmark'}, 'Location', 'south');
        set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
    end
end

%% RLS forgetting-factor sweep: L = 32, all four recordings
NR_all = zeros(numel(lams), numel(files));
NR_ben = zeros(1, numel(files));
for f = 1:numel(files)
    [Z, Fs]   = audioread(files{f});
    Z         = Z(:, 1);
    RZ_0      = mean(Z(1 : round(Fs*initial_segment)).^2);
    sweep_len = min(numel(Z), round(Fs*sweep_seconds));
    Zsweep    = Z(1:sweep_len);
    delta     = 0.1 * RZ_0;
    tailIdx   = round(0.8*sweep_len):sweep_len;
    NRfun     = @(e) 10*log10( mean(Zsweep(tailIdx).^2) / mean(e(tailIdx).^2) );
    for j = 1:numel(lams)
        NR_all(j, f) = NRfun( rlsRun(Zsweep, L_rls, lams(j), delta) );
    end
    NR_ben(f) = NRfun( Zsweep - [0; Zsweep(1:end-1)] );
end
names = strrep(files, '.wav', '');
fprintf('\n===== RLS, L = %d: NR [dB] versus lambda =====\n', L_rls);
fprintf('%-10s', 'lambda');  fprintf('%-16s', names{:});  fprintf('\n');
for j = 1:numel(lams)
    fprintf('%-10.4g', lams(j));  fprintf('%-16.3f', NR_all(j, :));  fprintf('\n');
end
fprintf('%-10s', 'benchmark');  fprintf('%-16.3f', NR_ben);  fprintf('\n');
[bestNR, bestIdx] = max(NR_all, [], 1);
fprintf('\n%-18s %-12s %-10s %-12s\n', 'recording', 'best lambda', 'NR [dB]', 'gain [dB]');
for f = 1:numel(files)
    fprintf('%-18s %-12.4g %-10.3f %-12.3f\n', names{f}, lams(bestIdx(f)), bestNR(f), bestNR(f) - NR_ben(f));
end
NR_plot = NR_all;  NR_plot(~isfinite(NR_plot)) = -60;   % diverged runs shown at the floor
ink = [0.10 0.10 0.10];
fg = figure('Color', 'w');  try, theme(fg, 'light'); end %#ok<TRYNC>
tl = tiledlayout(fg, 2, 2);
title(tl,  sprintf('RLS noise reduction versus forgetting factor, L = %d', L_rls), 'Color', ink);
xlabel(tl, '\lambda', 'Color', ink);
ylabel(tl, 'NR [dB]', 'Color', ink);
for f = 1:numel(files)
    ax = nexttile;  hold(ax, 'on');
    h1 = plot(ax, 1:numel(lams), NR_plot(:, f), '-o', 'Color', [0.10 0.45 0.75], 'LineWidth', 1.6);
    h2 = plot(ax, bestIdx(f), NR_plot(bestIdx(f), f), 'p', 'MarkerSize', 12, ...
              'MarkerFaceColor', [0.80 0.30 0.10], 'MarkerEdgeColor', ink);
    h3 = yline(ax, NR_ben(f), '--', 'Color', ink, 'LineWidth', 1.2);
    set(ax, 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink);
    grid(ax, 'on');  xticks(ax, 1:numel(lams));  xticklabels(ax, string(lams));
    title(ax, files{f}, 'Color', ink, 'Interpreter', 'none');
    if f == 1
        lg = legend(ax, [h1 h2 h3], {'RLS', 'best', 'benchmark'}, 'Location', 'south');
        set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
    end
end

%% Q5(a): benchmark versus the chosen LMS and RLS settings

Zs_all = cell(1, nf);  Fs_all = zeros(1, nf);
E_ben  = cell(1, nf);  E_lms = cell(1, nf);  E_rls = cell(1, nf);
NR = zeros(3, nf);                                  % rows: benchmark, LMS, RLS
for f = 1:nf
    [Z, Fs]   = audioread(files{f});
    Z         = Z(:, 1);
    RZ_0      = mean(Z(1 : round(Fs*initial_segment)).^2);
    sweep_len = min(numel(Z), round(Fs*sweep_seconds));
    Zs        = Z(1:sweep_len);
    mu        = mult_lms * 0.05 / (L_lms * RZ_0);
    delta     = 0.1 * RZ_0;
    E_ben{f}  = Zs - [0; Zs(1:end-1)];              % previous-sample predictor
    E_lms{f}  = lmsRun(Zs, L_lms, mu);
    E_rls{f}  = rlsRun(Zs, L_rls, lam, delta);
    Zs_all{f} = Zs;  Fs_all(f) = Fs;
    tailIdx   = round(0.8*sweep_len):sweep_len;
    NRfun     = @(e) 10*log10( mean(Zs(tailIdx).^2) / mean(e(tailIdx).^2) );
    NR(:, f)  = [NRfun(E_ben{f}); NRfun(E_lms{f}); NRfun(E_rls{f})];
end
names = strrep(files, '.wav', '');
fprintf('\n===== Q5(a): NR [dB], last 20%% of the first %d s =====\n', sweep_seconds);
fprintf('%-12s', '');  fprintf('%-16s', names{:});  fprintf('\n');
fprintf('%-12s', 'benchmark');  fprintf('%-16.3f', NR(1, :));  fprintf('\n');
fprintf('%-12s', 'LMS');        fprintf('%-16.3f', NR(2, :));  fprintf('\n');
fprintf('%-12s', 'RLS');        fprintf('%-16.3f', NR(3, :));  fprintf('\n');
fprintf('%-12s', 'LMS gain');   fprintf('%-16.3f', NR(2, :) - NR(1, :));  fprintf('\n');
fprintf('%-12s', 'RLS gain');   fprintf('%-16.3f', NR(3, :) - NR(1, :));  fprintf('\n');

M   = 2400;                                         % window: 50 ms at 48 kHz
ink = [0.10 0.10 0.10];
cols = [0.45 0.45 0.45;  0.10 0.45 0.75;  0.80 0.30 0.10;  0.10 0.55 0.25];
locPow = @(x) filter(ones(M, 1)/M, 1, x(:).^2);     % causal window of eq. (11)
fg = figure('Color', 'w');  try, theme(fg, 'light'); end %#ok<TRYNC>
tl = tiledlayout(fg, 2, 2);
title(tl,  sprintf('Local power, M = %d samples', M), 'Color', ink);
xlabel(tl, 'time [s]', 'Color', ink);
ylabel(tl, 'power [dB]', 'Color', ink);
for f = 1:nf
    ax = nexttile;  hold(ax, 'on');
    t  = (0:numel(Zs_all{f})-1) / Fs_all(f);
    h  = gobjects(1, 4);
    sig = {Zs_all{f}, E_ben{f}, E_lms{f}, E_rls{f}};
    lab = {'original', ...
           sprintf('benchmark, NR = %.2f dB', NR(1, f)), ...
           sprintf('LMS L=%d, NR = %.2f dB', L_lms, NR(2, f)), ...
           sprintf('RLS L=%d, \\lambda=%g, NR = %.2f dB', L_rls, lam, NR(3, f))};
    for k = 1:4
        h(k) = plot(ax, t, 10*log10(locPow(sig{k}) + eps), 'Color', cols(k, :), 'LineWidth', 1.2);
    end
    set(ax, 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink);
    grid(ax, 'on');
    title(ax, files{f}, 'Color', ink, 'Interpreter', 'none');
    lg = legend(ax, h, lab, 'Location', 'best', 'FontSize', 7);
    set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
end

%% Q5(c): NR on the interval after adaptation
t_start = 5;                                        % [s], chosen from the power curves
NRc = zeros(3, nf);                                 % rows: benchmark, LMS, RLS
for f = 1:nf
    Zs    = Zs_all{f};  Fs = Fs_all(f);
    idx   = round(t_start*Fs) : numel(Zs);          % same interval for all three
    NRfun = @(e) 10*log10( mean(Zs(idx).^2) / mean(e(idx).^2) );
    NRc(:, f) = [NRfun(E_ben{f}); NRfun(E_lms{f}); NRfun(E_rls{f})];
end
names = strrep(files, '.wav', '');
fprintf('\n===== Q5(c): NR [dB] from %g s to the end of the first %d s =====\n', t_start, sweep_seconds);
fprintf('%-12s', '');  fprintf('%-16s', names{:});  fprintf('\n');
fprintf('%-12s', 'benchmark');  fprintf('%-16.3f', NRc(1, :));  fprintf('\n');
fprintf('%-12s', 'LMS');        fprintf('%-16.3f', NRc(2, :));  fprintf('\n');
fprintf('%-12s', 'RLS');        fprintf('%-16.3f', NRc(3, :));  fprintf('\n');

%% Q5(d): power curves, one panel per recording and algorithm
M      = 2400;
ink    = [0.10 0.10 0.10];
locPow = @(x) filter(ones(M, 1)/M, 1, x(:).^2);     % causal window of eq. (11)
algs   = {'LMS', 'RLS'};
Eall   = {E_lms, E_rls};
pars   = {sprintf('L = %d, \\mu = \\mu_0', L_lms), ...
          sprintf('L = %d, \\lambda = %g, \\delta = 0.1R_Z[0]', L_rls, lam)};
for a = 1:2
    fg = figure('Color', 'w');  try, theme(fg, 'light'); end %#ok<TRYNC>
    tl = tiledlayout(fg, 2, 2);
    title(tl,  sprintf('%s, %s, M = %d samples', algs{a}, pars{a}, M), 'Color', ink);
    xlabel(tl, 'time [s]', 'Color', ink);
    ylabel(tl, 'power [dB]', 'Color', ink);
    for f = 1:nf
        ax = nexttile;  hold(ax, 'on');
        t  = (0:numel(Zs_all{f})-1) / Fs_all(f);
        h1 = plot(ax, t, 10*log10(locPow(Zs_all{f})   + eps), 'Color', [0.45 0.45 0.45], 'LineWidth', 1.2);
        h2 = plot(ax, t, 10*log10(locPow(E_ben{f})    + eps), '--', 'Color', [0.10 0.45 0.75], 'LineWidth', 1.0);
        h3 = plot(ax, t, 10*log10(locPow(Eall{a}{f})  + eps), 'Color', [0.80 0.30 0.10], 'LineWidth', 1.4);
        xline(ax, t_start, ':', 'Color', ink, 'LineWidth', 1.2);
        set(ax, 'Color', 'w', 'XColor', ink, 'YColor', ink, 'GridColor', ink);
        grid(ax, 'on');
        title(ax, sprintf('%s, NR = %.2f dB', files{f}, NRc(a+1, f)), 'Color', ink, 'Interpreter', 'none');
        lg = legend(ax, [h1 h2 h3], {'original', sprintf('benchmark (NR = %.2f dB)', NRc(1, f)), 'prediction error'}, ...
                    'Location', 'southoutside', 'Orientation', 'horizontal', 'FontSize', 7);
        set(lg, 'Color', 'w', 'TextColor', ink, 'EdgeColor', ink);
    end
end

%% Helper functions to sound the wave
function playSig(x, gain, Fs)
% Play a signal after attenuation; stops any previous playback first
    old = getappdata(0, 'rtPlayer');
    if ~isempty(old) && isvalid(old), stop(old); end
    y  = max(min(gain * x(:), 1), -1);        % attenuate and guard against clipping
    ap = audioplayer(y, Fs);
    setappdata(0, 'rtPlayer', ap);
    play(ap);
end

function stopSig()
    old = getappdata(0, 'rtPlayer');
    if ~isempty(old) && isvalid(old), stop(old); end
end