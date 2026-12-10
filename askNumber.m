function x = askNumber(prompt, isValid)
    while true
        x = input(prompt);
        if isnumeric(x) && isscalar(x) && isreal(x) && isValid(x)
            return
        end
        disp('Invalid value, try again.');
    end
end