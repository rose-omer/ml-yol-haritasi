def dmd_egit(ad, adim=int(1500 * HIZ), reg=0.0, fake_orani=1, gan=0.0, tohum=0, init="ogretmen"):
    """Generator G(z) (zamansız: t = 1 sabit girdi); gerçek skor = dondurulmuş öğretmen, sahte skor = öğrenilen x^ ağı."""
    torch.manual_seed(tohum)
    G = copy.deepcopy(OGRT) if init == "ogretmen" else Ag()
    for p in G.parameters():
        p.requires_grad_(True)
    sahte = copy.deepcopy(OGRT)
    for p in sahte.parameters():
        p.requires_grad_(True)
    og = torch.optim.Adam(G.parameters(), lr=2e-4)
    os_ = torch.optim.Adam(sahte.parameters(), lr=1e-3)
    if gan > 0:
        D = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
        od = torch.optim.Adam(D.parameters(), lr=1e-3)
    g1 = lambda z: xhat(G, z, torch.tensor(1.0))
    if reg > 0:
        zr = torch.randn(4096, 2)
        yr = ornekle(OGRT_F, zr, 64)                                      # eşleştirilmiş veri (makale §3.3)
    for it in range(adim):
        # --- üretici güncellemesi (Eşitlik (7)-(8) + isteğe bağlı regresyon / GAN)
        z = torch.randn(512, 2)
        x = g1(z)
        t = 0.02 + 0.96 * torch.rand(512)                                # Tmin = 0,02 T, Tmax = 0,98 T
        xt = al(t)[:, None] * x + sg(t)[:, None] * torch.randn(512, 2)
        with torch.no_grad():
            mb = xhat(OGRT, xt, t)
            mf = xhat(sahte, xt, t)
            s_gercek = -(xt - al(t)[:, None] * mb) / sg(t)[:, None] ** 2             # (4)
            s_sahte = -(xt - al(t)[:, None] * mf) / sg(t)[:, None] ** 2              # (5)
            ort_hata = (mb - x).abs().mean(1, keepdim=True)                           # ||mu_base - x||_1 / (C S)
            w = sg(t)[:, None] ** 2 / al(t)[:, None] / ort_hata                       # (8)
            g = w * al(t)[:, None] * (s_sahte - s_gercek)                             # (7)
        kayip_g = (g * x).sum() / 512
        if reg > 0:
            j = torch.randint(0, 4096, (256,))
            kayip_g = kayip_g + reg * F.mse_loss(g1(zr[j]), yr[j])
        if gan > 0:
            kayip_g = kayip_g + gan * F.softplus(-D(x)).mean()
        og.zero_grad()
        kayip_g.backward()
        og.step()
        # --- sahte skor (ve ayırıcı) güncellemesi (Eşitlik (6))
        for _ in range(fake_orani):
            with torch.no_grad():
                x = g1(torch.randn(512, 2))
            t = torch.rand(512).clamp(1e-3, 1.0)
            e = torch.randn(512, 2)
            z_ = al(t)[:, None] * x + sg(t)[:, None] * e
            v_ = al(t)[:, None] * e - sg(t)[:, None] * x
            ks = F.mse_loss(sahte(z_, t), v_)
            os_.zero_grad()
            ks.backward()
            os_.step()
            if gan > 0:
                gercek, _ = veri(512)
                kd = F.softplus(-D(gercek)).mean() + F.softplus(D(x)).mean()
                od.zero_grad()
                kd.backward()
                od.step()
    with torch.no_grad():
        return g1(Z_EV)
