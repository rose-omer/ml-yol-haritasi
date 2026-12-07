MU4, S4, SD4 = 1.0, 0.5, 0.5       # veri N(1; 0,5^2); sigma_d = 0,5
d64 = torch.float64


def m_t(t):
    return torch.cos(t) * MU4


def V_t(t):
    return torch.cos(t) ** 2 * S4 ** 2 + torch.sin(t) ** 2 * SD4 ** 2


def v_trig(x, t):
    """Marjinal TrigFlow hızı dx/dt: standartlaşmış koordinat (x - m)/sqrt(V) sabit."""
    dm = -torch.sin(t) * MU4
    dV = 2 * torch.cos(t) * (-torch.sin(t)) * S4 ** 2 + 2 * torch.sin(t) * torch.cos(t) * SD4 ** 2
    return dm + dV / (2 * V_t(t)) * (x - m_t(t))


def f_trig(x, t):
    """Tam tutarlılık fonksiyonu: t'den 0'a (x_0 = m_0 + sqrt(V_0) c, V_0 = S4^2)."""
    return MU4 + (x - m_t(t)) * S4 / torch.sqrt(V_t(t))
