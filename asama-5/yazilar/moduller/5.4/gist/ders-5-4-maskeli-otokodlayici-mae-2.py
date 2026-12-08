def tup_maskele(x, oran, T):
    B, N, D = x.shape
    Nxy = N // T
    tut_xy = int(Nxy * (1 - oran))
    gurultu = torch.rand(B, Nxy, device=x.device)
    ids_xy = gurultu.argsort(1)[:, :tut_xy]                        # görünür uzamsal konumlar
    t = torch.arange(T, device=x.device).view(1, T, 1) * Nxy
    ids_keep = (t + ids_xy.unsqueeze(1)).reshape(B, T * tut_xy)     # her zamanda aynı konumlar
    maske_xy = torch.ones(B, Nxy, device=x.device)
    maske_xy.scatter_(1, ids_xy, 0)
    maske = maske_xy.repeat(1, T)                                   # (B, T*Nxy), zaman öncelikli
    x_gor = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    return x_gor, maske, ids_keep

x = torch.randn(2, 8 * 196, 4)
xg, m, _ = tup_maskele(x, 0.9, 8)
print(xg.shape, bool((m.view(2, 8, 196) == m.view(2, 8, 196)[:, :1]).all()))
# torch.Size([2, 152, 4]) True
