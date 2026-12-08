TMAX, EPS, RHO, SIGD = 8.0, 0.002, 7.0, 1.5   # T, epsilon, rho (Karras), sigma_data (halka std ~ 1,42)


def karras(N):
    """t_i = (eps^(1/rho) + (i-1)/(N-1) (T^(1/rho) - eps^(1/rho)))^rho, i = 1..N (makale §4)."""
    i = torch.arange(N, dtype=torch.float32)
    return (EPS ** (1 / RHO) + i / (N - 1) * (TMAX ** (1 / RHO) - EPS ** (1 / RHO))) ** RHO


def c_skip(t, eps=EPS):
    return SIGD ** 2 / ((t - eps) ** 2 + SIGD ** 2)


def c_out(t, eps=EPS):
    return SIGD * (t - eps) / torch.sqrt(SIGD ** 2 + t ** 2)


def c_skip_edm(t):
    return SIGD ** 2 / (t ** 2 + SIGD ** 2)
