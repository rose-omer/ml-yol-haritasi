def egit(V, ornekleyici, d, derinlik, tohum, qk_norm=True, adim=None, ad=""):
    """SD3 hedefi: z_t = (1-t) x0 + t eps, hedef eps - x0; t ~ ornekleyici; yazı %10 oranında boş tokenlarla değiştirilir."""
    adim = adim or ADIM
    vae, mu_e, sig_e, ye, c, sinif, mu_ref, S_ref = V
    tohum_sabitle(tohum)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    model = MMDiT(d, derinlik, bas=max(1, d // 16), qk_norm=qk_norm).to(CIHAZ)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0, fused=True)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for gr in opt.param_groups:
            gr["lr"] = LR * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        j = torch.randint(0, mu_e.shape[0], (BATCH,), device=CIHAZ)
        x0 = c * (mu_e[j] + sig_e[j] * torch.randn(BATCH, 16, device=CIHAZ))
        yz = yazi_ver(ye[j])
        yz = torch.where((torch.rand(BATCH, device=CIHAZ) < SINIF_DUSUR)[:, None], torch.full_like(yz, BOS), yz)
        eps = torch.randn_like(x0)
        t = ornekleyici(BATCH, g).clamp(1e-4, 1 - 1e-4).float()    # örnekleyiciler float64 üretir
        zt = (1 - t[:, None]) * x0 + t[:, None] * eps
        v = model(zt.reshape(-1, 1, 4, 4), t, yz).reshape(BATCH, 16)
        kayip = ((v - (eps - x0)) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 300:
            son.append(kayip.item())
    for q_ in ema.parameters():
        q_.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0


@torch.no_grad()
def ornekle(model, y, n_adim, s, tohum=123):
    """Euler, t = 1 -> 0 kaydırılmış takvimle; ağ çağrısı sayısı n_adim."""
    tohum_sabitle(tohum)
    tk = takvim(n_adim, s)
    x = torch.randn(len(y), 16, device=CIHAZ)
    yz = yazi_ver(y)
    for k in range(n_adim):
        t = torch.full((len(y),), float(tk[k]), device=CIHAZ)
        v = model(x.reshape(-1, 1, 4, 4), t, yz).reshape(-1, 16)
        x = x + float(tk[k + 1] - tk[k]) * v
    return x


@torch.no_grad()
def dogrulama_kaybi(model, zt, yt):
    """SD3 §5.3.3: eşit aralıklı t düzeylerinde ayrı ayrı doğrulama kaybı (hız kaybı); düzey ortalaması ve düzey vektörü."""
    g = torch.Generator(device=CIHAZ).manual_seed(11)
    eps = torch.randn(zt.shape, device=CIHAZ, generator=g)
    yz = yazi_ver(yt)
    kay = []
    for tk in SEVIYE.tolist():
        t = torch.full((zt.shape[0],), tk, device=CIHAZ)
        zz = (1 - tk) * zt + tk * eps
        v = torch.cat([model(zz[i:i + 5000].reshape(-1, 1, 4, 4), t[i:i + 5000], yz[i:i + 5000]).reshape(-1, 16) for i in range(0, zt.shape[0], 5000)])
        kay.append(((v - (eps - zt)) ** 2).sum(1).mean().item())
    return float(np.mean(kay)), kay
