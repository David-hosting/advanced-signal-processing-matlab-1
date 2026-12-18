function znext = adaptivepredict(zvec)
% ADAPTIVEPREDICT  One-step RLS predictor of the next noise sample.
%   zvec  - consecutive noise samples in time order (last sample is z_n)
%   znext - scalar prediction of z_{n+1}
%   RLS settings: L = 16 taps, lambda = 0.999, delta = 0.1*R_Z[0].

    % Input cleaning: column vector, double precision, no NaN/Inf
    zvec = double(zvec(:));
    zvec(~isfinite(zvec)) = 0;

    % Parameters
    L      = 16;        % filter order
    lambda = 0.999;     % forgetting factor (memory of about 1000 samples)
    Nmax   = 8000;      % older samples weigh less than exp(-8) and are ignored
    invLam = 1 / lambda;

    % Too few samples to adapt the filter: zero-mean noise, so predict 0
    if numel(zvec) < 3*L
        znext = 0;
        return;
    end

    % Keep only the most recent samples
    zvec = zvec(max(1, end-Nmax+1):end);

    % RLS initialization: w = 0, P = I/delta, delta = 0.1*R_Z[0]
    % (the lower bound handles an all-zero input)
    delta = max(0.1 * mean(zvec.^2), 1e-8);
    w = zeros(L, 1);
    P = eye(L) / delta;

    % RLS recursion over the window
    for n = L+1 : numel(zvec)
        Y  = zvec(n-L : n-1);               % the L previous samples
        e  = zvec(n) - w.' * Y;             % a-priori prediction error
        Py = P * Y;
        k  = Py / (lambda + Y.' * Py);      % gain vector
        w  = w + k * e;                     % weight update
        P  = invLam * (P - k * Py.');       % inverse-correlation update
        P  = (P + P.') / 2;                 % keep P symmetric
    end

    % Prediction of the next sample from the L most recent samples
    znext = w.' * zvec(end-L+1:end);

    % Safety: invalid output -> last sample; absurdly large output -> clip
    if ~isfinite(znext)
        znext = zvec(end);
    else
        lim   = 3 * max(abs(zvec));
        znext = max(min(znext, lim), -lim);
    end
end