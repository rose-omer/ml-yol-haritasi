def ince_ayar(o, taban, yontem, sinif, seed, n=None, adim=None, r=4, hedefler=DIKKAT, gomme=True, onsel=None,
              onsel_agirlik=1.0, lr=None, batch=None, alpha=None, kayip_izle=False):
    """yontem: 'ti' (yalnız gömme satırı), 'lora', 'tam'. Döndürür (model, bilgi)."""
    n = n or IYILESTIR["n"]
    adim = adim or IYILESTIR["adim"]
    batch = batch or IYILESTIR["batch"]
    m = copy.deepcopy(taban)
    for q in m.parameters():
        q.requires_grad_(False)
    tohum_sabitle(1000 + seed)
    idx_tum = torch.nonzero(o.Y == sinif).flatten()
    sec = idx_tum[torch.randperm(len(idx_tum), device=idx_tum.device)[: 2 * n]]
    egitim_idx, disarida_idx = sec[:n], sec[n:2 * n]
    gruplar = []
    if yontem == "lora":
        lora_ekle(m, hedefler, r, alpha)
        lp = [q for _, mm in lora_modulleri(m) for q in (mm.A, mm.B)]
        gruplar.append(dict(params=lp, lr=lr or LR_LORA))
    elif yontem == "tam":
        for q in m.parameters():
            q.requires_grad_(True)
        gruplar.append(dict(params=[q for ad, q in m.named_parameters() if not ad.startswith("y_gom")], lr=lr or LR_TAM))
    if gomme or yontem == "ti":
        m.y_gom.weight.requires_grad_(True)
        gruplar.append(dict(params=[m.y_gom.weight], lr=LR_GOMME))
    egitilebilir = sum(q.numel() for g in gruplar for q in g["params"] if q is not m.y_gom.weight) + (m.y_gom.weight.shape[1] if (gomme or yontem == "ti") else 0)
    opt = torch.optim.AdamW(gruplar, weight_decay=0.0)
    for g in opt.param_groups:
        g["lr0"] = g["lr"]
    maske = torch.zeros_like(m.y_gom.weight)
    maske[sinif] = 1.0
    izle = []
    for i in range(1, adim + 1):
        for g in opt.param_groups:
            g["lr"] = g["lr0"] * min(1.0, i / 20)
        j = egitim_idx[torch.randint(0, n, (batch,), device=CIHAZ)]
        x1 = o.c * (o.mu[j] + o.sig[j] * torch.randn(batch, 16, device=CIHAZ))
        y = torch.full((batch,), sinif, device=CIHAZ)
        if onsel is not None:
            pj = torch.randint(0, len(onsel[0]), (batch,), device=CIHAZ)
            x1 = torch.cat([x1, onsel[0][pj]])
            y = torch.cat([y, onsel[1][pj]])
        B_ = len(x1)
        x0 = torch.randn_like(x1)
        t = torch.rand(B_, device=CIHAZ)
        xt = (1 - (1 - SMIN) * t[:, None]) * x0 + t[:, None] * x1
        hedef = x1 - (1 - SMIN) * x0
        v = m(xt.reshape(-1, 1, 4, 4), t, y).reshape(B_, 16)
        kayip_e = ((v - hedef) ** 2).sum(1)
        if onsel is not None:
            kayip = kayip_e[:batch].mean() + onsel_agirlik * kayip_e[batch:].mean()
        else:
            kayip = kayip_e.mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        if m.y_gom.weight.grad is not None:
            m.y_gom.weight.grad.mul_(maske)
        torch.nn.utils.clip_grad_norm_([q for g in gruplar for q in g["params"]], 1.0)
        opt.step()
        if kayip_izle and i % 50 == 0:
            izle.append(kayip.item())
    for q in m.parameters():
        q.requires_grad_(False)
    return m, dict(egitilebilir=egitilebilir, egitim_idx=egitim_idx, disarida_idx=disarida_idx, izle=izle, son_kayip=kayip.item())
