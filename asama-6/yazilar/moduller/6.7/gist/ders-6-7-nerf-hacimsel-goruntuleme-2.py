def ters_cdf(ts, w, Nf, g, rastgele=True):
    """Parçalı sabit PDF'den Nf örnek: kutular [t_i, t_(i+1)], son kutu t_f'ye kadar; ağırlık w_i (+1e-5)."""
    R, N = ts.shape
    kenar = torch.cat([ts, torch.full((R, 1), TF, device=ts.device)], -1)        # (R, N+1)
    p = w + 1e-5
    p = p / p.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros(R, 1, device=ts.device), torch.cumsum(p, -1)], -1)
    u = (torch.arange(Nf, device=ts.device)[None] + (torch.rand(R, Nf, device=ts.device, generator=g) if rastgele else 0.5)) / Nf
    u = u.expand(R, Nf)
    u = u.contiguous()
    i = torch.searchsorted(cdf.contiguous(), u, right=True).clamp(1, N) - 1
    c0, c1 = cdf.gather(1, i), cdf.gather(1, i + 1)
    t0, t1 = kenar.gather(1, i), kenar.gather(1, i + 1)
    return t0 + (u - c0) / (c1 - c0).clamp_min(1e-12) * (t1 - t0)
