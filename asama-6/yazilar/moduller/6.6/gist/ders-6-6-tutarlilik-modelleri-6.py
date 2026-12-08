MU7, S7 = 1.0, 0.5


def m7(t):
    return (1 - t) * MU7


def V7(t):
    return (1 - t) ** 2 * S7 ** 2 + t ** 2


def v7(z, t):
    """Marjinal hız E[eps - x | z_t] (z_t = (1-t) x + t eps, t = 1 gürültü)."""
    return (t - (1 - t) * S7 ** 2) / V7(t) * (z - m7(t)) - MU7


def z_gec(z, t, r):
    """Tam akış: z_t -> z_r (standartlaşmış koordinat sabit)."""
    return m7(r) + (z - m7(t)) * torch.sqrt(V7(r) / V7(t))


def u7(z, r, t):
    """Tam ortalama hız: u = (z_t - z_r)/(t - r)."""
    return (z - z_gec(z, t, r)) / (t - r)
