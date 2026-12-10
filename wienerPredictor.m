function [R, p, wopt] = wienerPredictor(alpha, sigmaN2, L)
% WIENERPREDICTOR  R, p and optimal weights for one-step AR(1)+noise prediction.
%   inputs : alpha, sigmaN2, L (filter length)
%   outputs: R (LxL), p (Lx1), wopt = R\p (Lx1)

    % 1. autocorrelation vector r_Z[l] for l = 0..L
    
    rt = zeros(1, L+1);
    for i = 0:L
        rt(i+1) = alpha^abs(i)/(1-alpha^2);
    end 

    % 2. R from the first L entries (Toeplitz)
    
    R = zeros(L);
    I = eye(L);

    for k = 1:L
        for l = 1:L
            R(k,l) = sigmaN2 * I(k,l) + rt(abs(k-l) + 1);
        end
    end

    % 3. p from entries 1..L (column)
    p = rt(1, 2:L+1).';

    % 4. optimal weights
    wopt = R\p;
end