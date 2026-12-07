def goruntule(c, sigma, ts, beyaz=True):
    """NeRF (3): ts (R, N) örnek konumları, δ_i = t_(i+1) - t_i, son δ = t_f - t_N. Dönüş: renk, ağırlık, derinlik, opaklık."""
    dl = torch.cat([ts[:, 1:] - ts[:, :-1], (TF - ts[:, -1:])], -1)
    al = 1.0 - torch.exp(-sigma * dl)
    T = torch.exp(-(torch.cumsum(sigma * dl, -1) - sigma * dl))        # üstel içinde j < i toplamı
    w = T * al
    C = (w[..., None] * c).sum(-2)
    D = (w * ts).sum(-1)
    A = w.sum(-1)
    if beyaz:
        C = C + (1.0 - A)[:, None]
    return C, w, D, A
