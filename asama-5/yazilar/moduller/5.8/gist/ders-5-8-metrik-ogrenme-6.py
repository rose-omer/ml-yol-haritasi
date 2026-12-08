for _ in range(adim_ep):
    for g in opt.param_groups:
        g["lr"] = kosinus_lr(adim, toplam, lr, adim_ep)
    sinif = torch.randperm(50, device=cihaz)[:P]
    sec = torch.rand(P, sinif_idx.shape[1], device=cihaz).argsort(1)[:, :K]
    idx = sinif_idx[sinif].gather(1, sec).reshape(-1)
    x, y = artir(x_tr[idx]), y_tr[idx]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = f(x)
    e = F.normalize(proj(h.float()), dim=1)
    etkin = torch.tensor(float("nan"))
    if isinstance(bas, AcisalBas) and marj_isinma:
        bas.m = m * min(1.0, adim / (marj_isinma * adim_ep))
    if kayip == "batch_hard" and ep >= yz_ep:
        L, etkin = batch_hard(e, y, marj, kok)
    elif kayip in ("batch_hard", "yari_zor"):
        L, etkin = yari_zor(e, y, marj, kok)
    elif kayip == "proxy":
        L = proxy_nca(e, y, bas.W, s)
    else:
        L = bas(e, y)
    opt.zero_grad(set_to_none=True)
    L.backward()
    opt.step()
