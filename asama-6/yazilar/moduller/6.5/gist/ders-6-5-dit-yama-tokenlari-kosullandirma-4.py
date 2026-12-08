def egit_dit(V, tur, p, d, derinlik, tohum, adim=ADIM, ad=""):
    """Ders 0018 hedefi (CFM, sigma_min = 0,01): E || x1 - (1-smin) x0 - v(x_t, t, y) ||^2, sınıf koşullu.
    Gizil x1 = c (mu + sigma eps); sınıf %10 oranında boş sınıfla değiştirilir (DiT; yönlendirme için)."""
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    model = DiT(p=p, d=d, derinlik=derinlik, bas=4, tur=tur).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x1 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        y = torch.where(torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR, torch.full_like(ye[j], 10), ye[j])
        x0 = torch.randn_like(x1)
        t = torch.rand(BATCH, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = model(xt.reshape(-1, C_GIZIL, I_GIZIL, I_GIZIL), t, y).reshape(BATCH, 16)
        kayip = ((v - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 500:
            son.append(kayip.item())
    for q in ema.parameters():
        q.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
