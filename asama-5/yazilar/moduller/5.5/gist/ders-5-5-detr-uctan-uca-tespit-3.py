def maliyet_matrisi(olasilik, kutu, gt_sinif, gt_kutu):
    """olasilik (N, K+1), kutu (N,4) cxcywh; gt_sinif (M,), gt_kutu (M,4). Dönüş (N, M) ve bileşenleri."""
    c_sinif = -olasilik[:, gt_sinif]
    c_l1 = torch.cdist(kutu, gt_kutu, p=1)
    _, g = giou_cift(cxcywh_xyxy(kutu), cxcywh_xyxy(gt_kutu))
    c_giou = -g
    return L_SINIF * c_sinif + L_L1 * c_l1 + L_GIOU * c_giou, c_sinif, c_l1, c_giou


def macar_kaybi(logit, kutu, gt_sinif, gt_kutu, es=None):
    """logit (N, K+1) son sütun = ∅; kutu (N,4). DETR (2): ayrıntılı sözlük döndürür (nesne sayısına bölünmüş)."""
    N, K1 = logit.shape
    M = len(gt_sinif)
    olas = logit.softmax(-1)
    C, _, _, _ = maliyet_matrisi(olas, kutu, gt_sinif, gt_kutu)
    if es is None:
        es = eslestir(C.double().cpu().numpy())
    hedef = torch.full((N,), K1 - 1, dtype=torch.long, device=logit.device)
    eslenen_q = [q for q in range(N) if es[q] >= 0]
    eslenen_g = [int(es[q]) for q in eslenen_q]
    hedef[eslenen_q] = gt_sinif[eslenen_g]
    w = torch.ones(N, dtype=logit.dtype, device=logit.device)
    w[hedef == K1 - 1] = EOS
    nll = F.cross_entropy(logit, hedef, reduction="none")
    ce_toplam = (w * nll).sum()
    l1 = (kutu[eslenen_q] - gt_kutu[eslenen_g]).abs().sum()
    _, gg = giou_cift(cxcywh_xyxy(kutu[eslenen_q]), cxcywh_xyxy(gt_kutu[eslenen_g]))
    giou_k = (1 - torch.diagonal(gg)).sum()
    return {"es": es, "ce_toplam": ce_toplam, "w_toplam": w.sum(), "l1": l1, "giou": giou_k, "M": M,
            "ce": ce_toplam / M, "l1_n": l1 / M, "giou_n": giou_k / M,
            "toplam": (L_SINIF * ce_toplam + L_L1 * l1 + L_GIOU * giou_k) / M}
