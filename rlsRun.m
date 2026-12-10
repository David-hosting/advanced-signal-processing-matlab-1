function e = rlsRun(z, L, lambda, delta)
% RLS one-step predictor.
%   z      - input signal (vector)
%   L      - filter order (number of taps)
%   lambda - forgetting factor, 0 < lambda <= 1
%   delta  - initialization, P_0 = delta^-1 * I
%   e      - prediction error e_n = z_n - w_{n-1}' * Y_n
    z  = z(:);
    N  = numel(z);
    zp = [zeros(L, 1); z];            % zero padding for n <= L
    w  = zeros(L, 1);
    P  = eye(L) / delta;
    e  = zeros(N, 1);
    for n = 1:N
        Yn   = zp(n+L-1 : -1 : n);
        e(n) = z(n) - w.'*Yn;         % a-priori error

        PY = P * Yn;
        k  = PY / (lambda + Yn.'*PY); % gain vector
        w  = w + k * e(n);
        P  = (P - k * PY.') / lambda;
        P  = (P + P.') / 2;           % keep P symmetric (numerical stability)
    end
end