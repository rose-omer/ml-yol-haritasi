def kaydir(t, s):
    """SD3 (23): t' = s t / (1 + (s-1) t); s = sqrt(m/n)."""
    return s * t / (1.0 + (s - 1.0) * t)


def log_snr(t):
    """lambda_t = log(a^2/b^2) = 2 log((1-t)/t) (rectified flow: a = 1-t, b = t)."""
    return 2.0 * np.log((1.0 - t) / t)


def takvim(n, s):
    """Euler takvimi: t_0 = 1 (gürültü) -> t_n = 0 (veri); kaydırmadan sonra (n + 1 değer)."""
    t = np.linspace(1.0, 0.0, n + 1)
    return kaydir(t, s)


def pi_ln(t, m=0.0, s=1.0):
    """SD3 (19): logit-normal yoğunluğu."""
    lg = np.log(t / (1.0 - t))
    return np.exp(-(lg - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi) * t * (1.0 - t))


def f_mode(u, s):
    """SD3 (20)."""
    return 1.0 - u - s * (np.cos(np.pi / 2 * u) ** 2 - 1.0 + u)


def f_mode_ters(t, s):
    """u = f_mode^{-1}(t), ikiye bölme (f azalan: f(0) = 1, f(1) = 0)."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    lo, hi = np.zeros_like(t), np.ones_like(t)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        art = f_mode(mid, s) < t
        hi = np.where(art, mid, hi)
        lo = np.where(art, lo, mid)
    return 0.5 * (lo + hi)


def pi_mode(t, s):
    """SD3: pi_mode(t; s) = |d f_mode^{-1}(t) / dt| = 1 / |f_mode'(u)|, u = f_mode^{-1}(t)."""
    u = f_mode_ters(t, s)
    df = -1.0 - s * (1.0 - np.pi / 2 * np.sin(np.pi * u))
    return 1.0 / np.abs(df)


def pi_cosmap(t):
    """SD3 (22)."""
    return 2.0 / (math.pi - 2 * math.pi * t + 2 * math.pi * t * t)


def pi_agirlik(t, pi):
    """SD3 (18): w^pi_t = t/(1-t) pi(t)."""
    return t / (1.0 - t) * pi


def t_uniform(B, g):
    return torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)


def t_lognorm(B, g, m=0.0, s=1.0):
    return torch.sigmoid(m + s * torch.randn(B, device=CIHAZ, generator=g, dtype=torch.float64))


def t_mode(B, g, s=1.29):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - u - s * (torch.cos(math.pi / 2 * u) ** 2 - 1.0 + u)


def t_cosmap(B, g):
    u = torch.rand(B, device=CIHAZ, generator=g, dtype=torch.float64)
    return 1.0 - 1.0 / (torch.tan(math.pi / 2 * u) + 1.0)
