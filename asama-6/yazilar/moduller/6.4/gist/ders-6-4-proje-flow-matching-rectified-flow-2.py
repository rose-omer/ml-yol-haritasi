def egit(x1_ornekle, smin, tohum, adim=ADIM, ciftler=None, baslangic=None, lr=LR, ad=""):
    """Kayıp: E || (x1 - (1-smin) x0) - v(psi_t(x0), t) ||^2, psi_t = (1-(1-smin) t) x0 + t x1  (Lipman (22)-(23)).
    smin = 0 ise rectified flow (RF (1)). `ciftler` = (Z0, Z1) verilirse (x0, x1) bu havuzdan (reflow).
    Döndürür: (EMA ağı, son 1000 adım kayıp ortalaması, süre sn)."""
    tohum_sabitle(tohum)
    model = HizAgi().to(CIHAZ)
    if baslangic is not None:
        model.load_state_dict(baslangic.state_dict())
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    son, t0 = [], time.time()
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, i / ISINMA) * 0.5 * (1 + math.cos(math.pi * i / adim))
        if ciftler is None:
            x1 = x1_ornekle(BATCH)
            x0 = torch.randn_like(x1)
        else:
            j = torch.randint(0, ciftler[0].shape[0], (BATCH,), device=CIHAZ)
            x0, x1 = ciftler[0][j], ciftler[1][j]
        t = torch.rand(BATCH, 1, device=CIHAZ)
        xt = (1 - (1 - smin) * t) * x0 + t * x1
        hedef = x1 - (1 - smin) * x0
        kayip = ((model(xt, t) - hedef) ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        d9.ema_guncelle(ema, model, EMA)
        if i > adim - 1000:
            son.append(kayip.item())
        if i % 5000 == 0:
            print(f"  [{ad}] adım {i:5d}: kayıp {kayip.item():.4f}  ({time.time() - t0:.0f} sn)", flush=True)
    for p in ema.parameters():
        p.requires_grad_(False)
    return ema, float(np.mean(son)), time.time() - t0
