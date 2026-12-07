def v_yonlendirilmis(z, t, c, w):
    """v_w = v_c + w (v_c - v_u): Ders 0014'ün (1 + w) biçimi; v, x^'ın doğrusal işlevi olduğu için eşdeğer."""
    vc = KOS(z, t, bir_sicak(c))
    vu = KOS(z, t, bir_sicak(torch.full_like(c, SIF)))
    return vc + w[:, None] * (vc - vu)


def egit_yonlendirme():
    """Öğrenci: girdi (z, t, sınıf, w); hedef v_w. Ağırlıklar öğretmenden, yeni w sütunu sıfır."""
    torch.manual_seed(12)
    og = Ag(ek=NSN + 2)
    with torch.no_grad():
        for a_, b_ in zip(og.f, KOS.f):
            if isinstance(a_, nn.Linear):
                if a_ is og.f[0]:
                    a_.weight.zero_()
                    a_.weight[:, :b_.weight.shape[1]] = b_.weight
                else:
                    a_.weight.copy_(b_.weight)
                a_.bias.copy_(b_.bias)
    for p in og.parameters():
        p.requires_grad_(True)
    o = torch.optim.Adam(og.parameters(), lr=1e-3)
    n = int(4000 * HIZ)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, n, eta_min=1e-5)
    for it in range(n):
        x, k = veri(1024)
        c = torch.randint(0, NSN, (1024,))
        w = W_MAX * torch.rand(1024)
        t = torch.rand(1024).clamp(1e-3, 1.0)
        e = torch.randn(1024, 2)
        z = al(t)[:, None] * x + sg(t)[:, None] * e
        with torch.no_grad():
            hedef = v_yonlendirilmis(z, t, c, w)
        kayip = F.mse_loss(og(z, t, torch.cat([bir_sicak(c), (w / W_MAX)[:, None]], 1)), hedef)
        o.zero_grad()
        kayip.backward()
        o.step()
        sc.step()
    for p in og.parameters():
        p.requires_grad_(False)
    return og, kayip.item()
