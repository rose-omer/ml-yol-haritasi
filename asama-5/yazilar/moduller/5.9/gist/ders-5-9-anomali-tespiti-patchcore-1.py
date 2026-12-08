def yerel_ortalama(f, p):
    """Denk. 1-3: f (N,C,h,w) -> her konumda p x p komşuluğun ortalaması (adım 1, aynı çözünürlük).
    Kenarlarda sıfır dolgu ve bölen p*p (torch varsayılanı)."""
    if p == 1:
        return f
    return F.avg_pool2d(f, kernel_size=p, stride=1, padding=p // 2)

def yama_ozniteligi(feats, katmanlar, p=3, d=1024, bs=16):
    """feats: {ad: (N,C,h,w)}. Her katman: komşuluk ortalaması; sonra ilk (en yüksek çözünürlüklü) katmanın
    boyutuna çift doğrusal büyütme; kanalda birleştirme; d verilmişse kanal ekseninde uyarlamalı ortalama ile d'ye indirme.
    Görüntü gruplarıyla işler (bellek). Dönüş: (N,h,w,D)."""
    h, w = feats[katmanlar[0]].shape[-2:]
    N = feats[katmanlar[0]].shape[0]
    out = None
    for s in range(0, N, bs):
        parca = []
        for k in katmanlar:
            g = yerel_ortalama(feats[k][s:s + bs], p)
            if g.shape[-2:] != (h, w):
                g = F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
            parca.append(g)
        z = torch.cat(parca, 1).permute(0, 2, 3, 1)       # (b,h,w,sum C)
        if d is not None and z.shape[-1] != d:
            z = F.adaptive_avg_pool1d(z.reshape(-1, 1, z.shape[-1]), d).reshape(-1, h, w, d)
        if out is None:
            out = torch.empty(N, h, w, z.shape[-1], device=z.device)
        out[s:s + bs] = z
    return out
