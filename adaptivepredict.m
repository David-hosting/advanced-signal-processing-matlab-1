function znext = adaptivepredict(zvec)
%UNTITLED Summary of this function goes here
%   Detailed explanation goes here

    L = 16;
    w = zeros(L, 1);

    Nmax = 20000;
    zvec = zvec(max(1, end-Nmax+1):end);

    lambda = 0.999;
    invLam = lambda^-1;
    % Case Z[n] = 0 forall n; 
    delta = max(0.1*mean(zvec.^2), 1e-8);    

    P = (1/delta) * eye(L);

    if numel(zvec) < 3*L
        znext = 0;
        return; 
    end 

    for n = L+1 : numel(zvec)
        Zk = zvec(n);
        Y = zvec(n-L : n-1);

        e = Zk - w.' * Y;
        
        Py = P * Y;
        k = Py/(lambda + Y.'*Py);

        w = w + k*e;
        
        P = invLam * (P - k*Py.');
        
        if mod(n, 1000) == 0
            P = (P + P') / 2;
        end 
    end 
    
    znext = w.' * zvec(end-L+1:end);
    if ~isfinite(znext)
        znext = 0;
    end 
end