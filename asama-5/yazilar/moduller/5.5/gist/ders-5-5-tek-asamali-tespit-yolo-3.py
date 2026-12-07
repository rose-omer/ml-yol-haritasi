def tal_ata(skor, tahmin, noktalar, gt_sinif, gt_kutu, topk=10, alpha=0.5, beta=6.0, adim=16, eps=1e-9):
    """Görev hizalı atama (TOOD), sıfırdan. skor [A,C] olasılık, tahmin [A,4] xyxy."""
    G, A = len(gt_kutu), len(noktalar)
    # 1) aday: nokta gt kutusunun içinde (kenarı adımdan küçük kutu adıma büyütülür)
    k = gt_kutu.clone()
    c, wh = (k[:, :2] + k[:, 2:]) / 2, k[:, 2:] - k[:, :2]
    wh = torch.where(wh < adim, torch.full_like(wh, adim), wh)
    k = torch.cat([c - wh / 2, c + wh / 2], 1)
    icinde = ((noktalar[None, :, 0] - k[:, None, 0] > eps) & (noktalar[None, :, 1] - k[:, None, 1] > eps)
              & (k[:, None, 2] - noktalar[None, :, 0] > eps) & (k[:, None, 3] - noktalar[None, :, 1] > eps))
    # 2) hizalama metriği t = s^alpha u^beta, yalnız adaylarda
    u = torch.zeros(G, A, dtype=skor.dtype)
    t = torch.zeros(G, A, dtype=skor.dtype)
    for g in range(G):
        i = icinde[g].nonzero().squeeze(1)
        ug = ciou_cift(gt_kutu[g].expand(len(i), 4), tahmin[i]).clamp(0)
        u[g, i] = ug
        t[g, i] = skor[i, gt_sinif[g]] ** alpha * ug ** beta
    # 3) her gt için en büyük k metrik
    poz = torch.zeros(G, A, dtype=torch.bool)
    for g in range(G):
        poz[g, torch.topk(t[g], topk).indices] = True
    poz &= icinde
    # 4) birden çok gt'ye atanan nokta en büyük IoU'lu gt'de kalır
    coklu = poz.sum(0) > 1
    en_iyi = u.argmax(0)
    for a in coklu.nonzero().squeeze(1).tolist():
        poz[:, a] = False
        poz[en_iyi[a], a] = True
    # 5) yumuşak hedef: t_hat = t * max(u) / max(t), gt başına
    tp, up = t * poz, u * poz
    t_hat = tp * up.amax(1, keepdim=True) / (tp.amax(1, keepdim=True) + eps)
    fg = poz.any(0)
    gidx = poz.to(torch.int64).argmax(0)
    hedef = torch.zeros(A, skor.shape[1], dtype=skor.dtype)
    hedef[fg, gt_sinif[gidx[fg]]] = t_hat.amax(0)[fg]
    return fg, gidx, hedef, t, u
