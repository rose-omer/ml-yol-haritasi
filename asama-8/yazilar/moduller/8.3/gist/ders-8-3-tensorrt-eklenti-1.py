def cipa_tablosu(img=IMG, strides=STRIDES):
    """(N,3): çıpa merkezi gx+0,5, gy+0,5 (ızgara birimi) ve adım. Sıra: seviye seviye, her seviyede satır satır."""
    satir = []
    for s in strides:
        g = img // s
        for gy in range(g):
            for gx in range(g):
                satir.append((gx + 0.5, gy + 0.5, float(s)))
    return np.array(satir, dtype=np.float32)


def ref_coz(dist, cls, tab):
    """PyTorch referansı. dist (B,N,4) = l,t,r,b (ızgara birimi); cls (B,N,C) logit; tab (N,3)."""
    import torch
    a = tab[:, :2].unsqueeze(0)
    s = tab[:, 2:3].unsqueeze(0)
    x1y1 = (a - dist[..., :2]) * s
    x2y2 = (a + dist[..., 2:]) * s
    kutu = torch.cat([x1y1, x2y2], dim=-1)
    m, k = cls.max(dim=-1)
    return kutu, torch.sigmoid(m), k.to(torch.int32)
