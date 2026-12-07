def pd_tur(ogr, N, tohum):
    """Öğrenci = öğretmenin kopyası; 2 öğretmen DDIM adımı -> 1 öğrenci adımı hedefi (makale (43))."""
    torch.manual_seed(tohum)
    ogrenci = copy.deepcopy(ogr)
    for p in ogrenci.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(ogrenci.parameters(), lr=1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, ADIM_PD, eta_min=1e-5)
    for it in range(ADIM_PD):
        x, _ = veri(1024)
        t = torch.randint(1, N + 1, (1024,)).float() / N              # t = i/N, i ~ Cat[1..N]
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            t1, t2 = t - 0.5 / N, (t - 1.0 / N).clamp(min=0)
            x1 = xhat(ogr, z, t)
            z1 = ddim_adim(z, x1, t, t1)
            x2 = xhat(ogr, z1, t1)
            z2 = ddim_adim(z1, x2, t1, t2)
            oran = (sg(t2) / sg(t))[:, None]
            xt = (z2 - oran * z) / (al(t2)[:, None] - oran * al(t)[:, None])
            vt = v_of_x(z, t, xt)
        kayip = F.mse_loss(ogrenci(z, t), vt)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in ogrenci.parameters():
        p.requires_grad_(False)
    return ogrenci, kayip.item()
