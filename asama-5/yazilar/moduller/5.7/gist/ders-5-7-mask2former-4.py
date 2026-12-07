def anlamsal_kural(sinif_logit, mask_logit):
    """Anlamsal: s(c,p) = sum_q p_q(c) sigma(m_q(p)); sınıf = argmax_c. Dönen (K,H,W) skor."""
    return torch.einsum("qc,qhw->chw", sinif_logit.softmax(-1)[:, :-1], mask_logit.sigmoid())

def panoptik_kural(sinif_logit, mask_logit, nthing=NTHING, esik=0.8, ortusme=0.8):
    """Panoptik (MaskFormer/Mask2Former sonrası işleme, resmî uygulamadaki gibi).
    1) skor = max_c p_q(c), etiket = argmax; 'nesne yok' ya da skor <= esik olan sorgular atılır.
    2) Her piksel, skorla ağırlıklı maskenin en büyük olduğu sorguya verilir: argmax_q s_q sigma(m_q(p)).
    3) Sorgunun payına düşen alan / özgün alan (sigma >= 0,5) < ortusme ise sorgu atılır.
    4) Aynı doku sınıfının sorguları tek segmentte birleşir. Dönen: seg (H,W) int32 (0 = boş), liste (id, sınıf, şey?, skor)."""
    p = sinif_logit.softmax(-1)
    skor, et = p.max(-1)
    tut = (et != sinif_logit.shape[-1] - 1) & (skor > esik)
    H, W = mask_logit.shape[-2:]
    seg = torch.zeros((H, W), dtype=torch.int32, device=mask_logit.device)
    bilgi = []
    if int(tut.sum()) == 0:
        return seg, bilgi
    m = mask_logit[tut].sigmoid()
    s, e = skor[tut], et[tut]
    atama = (s[:, None, None] * m).argmax(0)
    sid, doku_bellek = 0, {}
    for k in range(m.shape[0]):
        alan = int((atama == k).sum())
        ozgun = int((m[k] >= 0.5).sum())
        if alan == 0 or ozgun == 0 or alan / ozgun < ortusme:
            continue
        sinif = int(e[k])
        sey = sinif < nthing
        if not sey and sinif in doku_bellek:
            seg[atama == k] = doku_bellek[sinif]
            continue
        sid += 1
        seg[atama == k] = sid
        bilgi.append((sid, sinif, sey, float(s[k])))
        if not sey:
            doku_bellek[sinif] = sid
    return seg, bilgi

def ornek_kural(sinif_logit, mask_logit, nthing=NTHING, ust=100):
    """Örnek: skor = p_q(c) * (mask>0 piksellerinde ortalama sigma); (sorgu, sınıf) çiftleri arasından en iyi 'ust' (yalnız şeyler)."""
    sk = sinif_logit.softmax(-1)[:, :nthing]
    v, idx = sk.flatten().topk(min(ust, sk.numel()))
    q, c = idx // nthing, idx % nthing
    ml = mask_logit[q]
    ikili = ml > 0
    mskor = (ml.sigmoid() * ikili).sum((1, 2)) / (ikili.sum((1, 2)) + 1e-6)
    return v * mskor, c, ikili
