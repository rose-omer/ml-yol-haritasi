def egit(taban, ad, X, Y, Xte, Yte, adim, p_dus, sifir=True, tohum=0, kontrol=(), izle_grad=False):
    torch.manual_seed(tohum)
    dn = Denetim(taban, sifir).to(CIHAZ)
    opt = torch.optim.Adam([p for p in dn.parameters() if p.requires_grad], lr=LR)
    g = torch.Generator(device=CIHAZ).manual_seed(tohum)
    gunluk = []
    t0 = time.time()
    for i in range(adim + 1):
        if i in kontrol:
            f1, f1e, dog, tan = degerlendir(taban, dn, Xte, Yte, 256, etiketli=False)
            gunluk.append((i, f1, f1e, dog, tan))
            print(f"  [{ad}] adım {i:5d}: etiketsiz kenar F1 = {f1:.4f} (şans {f1e:.4f})  sınıf doğruluğu = {dog:.4f}  tanınırlık = {tan:.4f}  [{time.time() - t0:.0f} s]")
        if i == adim:
            break
        j = torch.randint(0, len(X), (BATCH,), device=CIHAZ, generator=g)
        x0, y = X[j], Y[j]
        hint = kenar(x0)
        dus = torch.rand(BATCH, device=CIHAZ, generator=g) < p_dus
        y = torch.where(dus, torch.full_like(y, NULL), y)
        t = torch.randint(1, 1001, (BATCH,), device=CIHAZ, generator=g)
        eps = torch.randn(x0.shape, device=CIHAZ, generator=g)
        a = ABAR_F[t - 1][:, None, None, None]
        xt = a.sqrt() * (2 * x0 - 1) + (1 - a).sqrt() * eps
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(CIHAZ == "cuda")):
            tah = eps_denetimli(taban, dn, xt, t, y, [(hint, 1.0)])
        kayip = F.mse_loss(tah.float(), eps)                           # makale (5)
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if izle_grad and i < 3:
            print(f"  [{ad}] adım {i}: kayıp {kayip.item():.4f}; gradyan normu: " + "; ".join(
                f"{k} {math.sqrt(sum((p.grad.float() ** 2).sum().item() for p in ps if p.grad is not None)):.3e}" for k, ps in dn.gruplar().items()))
        opt.step()
    return dn, gunluk, time.time() - t0
