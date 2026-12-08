def cift_bce(x, y):
    """x (N,P) logit, y (M,P) hedef [0,1]. Çıktı (N,M): P noktada ortalama ikili çapraz entropi (matris çarpımıyla)."""
    P = x.shape[1]
    poz, neg = F.softplus(-x), F.softplus(x)        # BCE(x,1), BCE(x,0)
    return (poz @ y.T + neg @ (1 - y).T) / P

def cift_dice(x, y):
    """x (N,P) logit, y (M,P). Dice maliyeti 1 - (2 sum(p g) + 1) / (sum p + sum g + 1), çıktı (N,M)."""
    p = x.sigmoid()
    return 1 - (2 * p @ y.T + 1) / (p.sum(1)[:, None] + y.sum(1)[None, :] + 1)

def esleme_maliyeti(sinif_logit, mask_logit, gt_sinif, gt_mask, nokta_xy, w=(2.0, 5.0, 5.0)):
    """sinif_logit (N,K+1); mask_logit (N,H,W); gt_sinif (M,) ; gt_mask (M,H,W) [0,1]; nokta_xy (1,K,2).
    Maliyet = w_cls * (-p[sınıf]) + w_ce * BCE + w_dice * Dice. Aynı K nokta tüm tahmin ve GT maskeleri için (makale §3.3)."""
    p = sinif_logit.softmax(-1)
    c_sinif = -p[:, gt_sinif]
    xp = nokta_ornekle(mask_logit, nokta_xy.expand(mask_logit.shape[0], -1, -1))
    yp = nokta_ornekle(gt_mask, nokta_xy.expand(gt_mask.shape[0], -1, -1))
    return w[0] * c_sinif + w[1] * cift_bce(xp, yp) + w[2] * cift_dice(xp, yp)
