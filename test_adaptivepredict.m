function test_adaptivepredict(filename, nPos, targetFs)
    if nargin < 2, nPos = 20; end
    if nargin < 3, targetFs = []; end

    % Load and make mono
    [z, Fs] = audioread(filename);
    z = double(z(:, 1));

    % Optional: really downsample the recording to targetFs
    if ~isempty(targetFs) && targetFs ~= Fs
        r = round(Fs/targetFs);          % decimation factor (6 for 48k -> 8k)
        z = movmean(z, r);               % crude low-pass to limit aliasing
        z = z(1:r:end);
        Fs = Fs/r;
    end
    N = numel(z);

    % Positions: spread between 2 seconds (or 10% of the file) and the end
    startSample = min(round(2*Fs), round(0.1*N));
    startSample = max(startSample, 200);
    pos = round(linspace(startSample, N-1, nPos));

    errOurs  = zeros(1, nPos);   % squared error of adaptivepredict
    errBench = zeros(1, nPos);   % benchmark: L = 1, w = 1  ->  zhat = z(p)
    errZero  = zeros(1, nPos);   % always predicting 0
    tCall    = zeros(1, nPos);   % runtime per call

    for i = 1:nPos
        p = pos(i);
        truth = z(p+1);
        tic;
        zhat = adaptivepredict(z(1:p));
        tCall(i) = toc;
        errOurs(i)  = (truth - zhat)^2;
        errBench(i) = (truth - z(p))^2;
        errZero(i)  = truth^2;
    end

    % Mean squared errors and noise reduction relative to the signal power
    pw = mean(z.^2);
    mseOurs = mean(errOurs);  mseBench = mean(errBench);  mseZero = mean(errZero);
    NR = @(m) 10*log10(pw / m);

    fprintf('File: %s   Fs = %d Hz   N = %d samples (%.1f s)\n', filename, Fs, N, N/Fs);
    fprintf('MSE ours  : %.3e   NR = %6.2f dB\n', mseOurs,  NR(mseOurs));
    fprintf('MSE bench : %.3e   NR = %6.2f dB\n', mseBench, NR(mseBench));
    fprintf('MSE zero  : %.3e   NR = %6.2f dB\n', mseZero,  NR(mseZero));
    fprintf('Time per call: mean %.2f s, max %.2f s\n', mean(tCall), max(tCall));

    % Plot: squared error at each position, ours vs benchmark
    figure('Color', 'w');
    semilogy(pos/Fs, errBench + eps, '-o', 'Color', [0.00 0.30 0.60], 'LineWidth', 1.5); hold on;
    semilogy(pos/Fs, errOurs  + eps, '-s', 'Color', [0.70 0.20 0.00], 'LineWidth', 1.5);
    grid on; set(gca, 'Color', 'w', 'XColor', 'k', 'YColor', 'k');
    xlabel('position [s]'); ylabel('squared error');
    legend('benchmark', 'adaptivepredict', 'Location', 'best');
    title(sprintf('%s: NR ours %.1f dB, benchmark %.1f dB', ...
          filename, NR(mseOurs), NR(mseBench)), 'Interpreter', 'none');
end