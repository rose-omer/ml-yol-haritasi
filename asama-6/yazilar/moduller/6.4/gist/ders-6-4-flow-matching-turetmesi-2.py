A = torch.tensor([1.0, -1.0], dtype=D)


def npdf(x, m, s):
    return torch.exp(-0.5 * ((x - m) / s) ** 2) / (s * SQ2PI)


def p_marj(t, x):
    """p_t(x) = 1/2 sum_i N(x; t a_i, (1-t)^2)  (OT yolu, sigma_min = 0)."""
    s = 1 - t
    return 0.5 * (npdf(x, t * A[0], s) + npdf(x, t * A[1], s))


def u_kos(t, x, a):
    """Koşullu hız u_t(x|a) = (a - x)/(1 - t)  (Lipman (21), sigma_min = 0)."""
    return (a - x) / (1 - t)


def u_marj(t, x):
    """Marjinal hız: koşullu hızların sonsal ortalaması = (tanh(x t/(1-t)^2) - x)/(1-t)."""
    return (torch.tanh(x * t / (1 - t) ** 2) - x) / (1 - t)
