function e = lmsRun(z, L, mu)
% LMS one-step predictor.
%   z  - input signal (vector)
%   L  - filter order (number of taps)
%   mu - step size
%   e  - prediction error e_n = z_n - w_n' * Y_n, with Y_n = [z_{n-1}; ...; z_{n-L}]
    z  = z(:);
    N  = numel(z);
    zp = [zeros(L, 1); z];            % zero padding for n <= L
    w  = zeros(L, 1);
    e  = zeros(N, 1);
    for n = 1:N
        Yn   = zp(n+L-1 : -1 : n);    % past L samples, newest first
        e(n) = z(n) - w.'*Yn;
        w    = w + mu * e(n) * Yn;
    end
end