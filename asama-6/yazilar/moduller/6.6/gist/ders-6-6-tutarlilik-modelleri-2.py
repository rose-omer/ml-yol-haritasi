def D_ogretmen(x, t):
    """Çözümlü E[x_0 | x_t] (x_t = x_0 + t z, Karras gösterimi): Gauss karışımı sonsal ortalaması."""
    t = t.reshape(-1, 1) if t.dim() else t
    v = SD ** 2 + t ** 2
    d2 = ((x[:, None, :] - MERKEZ[None]) ** 2).sum(-1)
    tt = t.reshape(-1, 1) if t.dim() else t
    r = torch.softmax(-0.5 * d2 / (v if v.dim() == 0 else v.reshape(-1, 1)), dim=1)
    vv = v if v.dim() == 0 else v.reshape(-1, 1, 1)
    m = MERKEZ[None] + (SD ** 2 / vv) * (x[:, None, :] - MERKEZ[None])
    return (r[..., None] * m).sum(1)


def pf_hiz(x, t):
    """Deneysel PF-ODE (3): dx/dt = -t s(x, t) = (x - D(x, t)) / t."""
    t = t.expand(x.shape[0]) if t.dim() == 0 else t
    return (x - D_ogretmen(x, t)) / t[:, None]
