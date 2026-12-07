def video_uret(rakam, gen):
    """Sabit hızlı hareketli rakam: (B, 1, 12, 12) -> video (B, NF, 20, 20) [-1, 1], hız sınıfı (B,)."""
    B = rakam.shape[0]
    aralik = KENAR - RAKAM                                  # 0..8
    vx = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)
    vy = torch.randint(-1, 2, (B,), generator=gen, device=rakam.device)

    def baslangic(v):
        u = torch.rand(B, generator=gen, device=rakam.device)
        top = (aralik - (NF - 1)) + 1                       # v = 0 olmayan: iki başlangıç
        s_pos = torch.where(v > 0, (u * 2).long(), (aralik - (u * 2).long()))
        s_sifir = (u * (aralik + 1)).long().clamp(max=aralik)
        return torch.where(v == 0, s_sifir, s_pos)
    x0, y0 = baslangic(vx), baslangic(vy)
    kanvas = torch.zeros(B, NF, KENAR, KENAR, device=rakam.device)
    ar = torch.arange(RAKAM, device=rakam.device)
    bi = torch.arange(B, device=rakam.device)
    for t in range(NF):
        r = (y0 + vy * t)[:, None] + ar[None]
        c = (x0 + vx * t)[:, None] + ar[None]
        kanvas[bi[:, None, None], t, r[:, :, None], c[:, None, :]] = rakam[:, 0]
    return kanvas * 2 - 1, (vx + 1) * 3 + (vy + 1)


def egit(model, uretec, adim, ad, egitilen=None):
    """Akış eşleme: x_t = (1 - t) x_0 + t eps, hedef v = eps - x_0 (t = 0 veri, t = 1 gürültü)."""
    model.to(CIHAZ).train()
    ps = [p for p in model.parameters() if p.requires_grad] if egitilen is None else egitilen
    opt = torch.optim.Adam(ps, lr=LR)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    son = 0.0
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = LR * min(1.0, i / 100) * (1 - 0.9 * i / adim)     # ısınma + doğrusal azalma (son lr = 0,1 LR)
        x0 = uretec()
        t = torch.rand(x0.shape[0], device=CIHAZ)
        eps = torch.randn_like(x0)
        xt = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * eps
        kayip = F.mse_loss(model(xt, t), eps - x0)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - EMA)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        son = 0.98 * son + 0.02 * kayip.item() if i > 1 else kayip.item()
    gecen = time.time() - t0
    print(f"  [{ad}] {adim} adım, {gecen:.0f} sn ({1000 * gecen / max(adim, 1):.0f} ms/adım), son kayıp (üstel ort.) {son:.4f}, "
          f"eğitilen parametre {sum(p.numel() for p in ps)} / toplam {parametre(model)}", flush=True)
    return ema, 1000 * gecen / max(adim, 1)


def olcutler(v, a2, a3, referans):
    """v: (N, F, H, W) [-1, 1]. Döndürür: sözlük."""
    m = ((v + 1) / 2).clamp(0, 1)
    kutle = m.sum(dim=(2, 3))                              # (N, F)
    xs = torch.arange(KENAR, device=v.device).float()
    cx = (m.sum(2) * xs).sum(-1) / (kutle + 1e-6)
    cy = (m.sum(3) * xs).sum(-1) / (kutle + 1e-6)
    t = torch.arange(NF, device=v.device).float()
    A = torch.stack([t, torch.ones_like(t)], 1)            # (F, 2)
    P = torch.linalg.pinv(A)                               # (2, F)
    sonuc = {}
    res = []
    egim = []
    for c in (cx, cy):
        kat = c @ P.T                                      # (N, 2): eğim, kesim
        res.append(((c - kat @ A.T) ** 2).mean(1))
        egim.append(kat[:, 0])
    sonuc["merkez_izi_rms"] = float(torch.sqrt((res[0] + res[1]) / 2).mean())
    ey = torch.stack(egim, 1)
    kay = kutle.min(1).values < 0.5 * kutle.median(1).values
    rms_v = torch.sqrt((res[0] + res[1]) / 2)
    uyum = ((ey - ey.round()).abs().amax(1) < 0.25) & (ey.abs().amax(1) < 1.25) & (rms_v < 0.3) & ~kay
    sonuc["hiz_uyumu"] = float(uyum.float().mean())
    sonuc["kaybolma"] = float(kay.float().mean())
    tah = a2(v.reshape(-1, 1, KENAR, KENAR))[0].argmax(1).reshape(-1, NF)
    sonuc["kimlik_tutarliligi"] = float((tah == tah[:, :1]).all(1).float().mean())
    sonuc["kare_farki"] = float((v[:, 1:] - v[:, :-1]).abs().mean())
    pf = a2(v.reshape(-1, 1, KENAR, KENAR))[1].reshape(-1, NF, 32)
    sonuc["oz_benz"] = float(F.cosine_similarity(pf[:, 1:], pf[:, :-1], dim=-1).mean())
    f2, f3 = ozellik(a2, a3, v)
    mu2, S2 = istatistik(f2)
    mu3, S3 = istatistik(f3)
    sonuc["fid_kare"] = frechet(mu2, S2, referans["mu2"], referans["S2"])
    sonuc["fvd"] = frechet(mu3, S3, referans["mu3"], referans["S3"])
    return sonuc
