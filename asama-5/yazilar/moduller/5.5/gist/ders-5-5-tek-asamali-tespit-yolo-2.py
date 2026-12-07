def fcos_noktalari(H, W, adimlar=FCOS_ADIM):
    """FCOS: öznitelik konumu (i, j) -> görüntüde (floor(s/2) + j s, floor(s/2) + i s)."""
    pts, sev = [], []
    for k, s in enumerate(adimlar):
        ys, xs = torch.meshgrid(torch.arange(H // s), torch.arange(W // s), indexing="ij")
        p = torch.stack([s // 2 + xs * s, s // 2 + ys * s], -1).reshape(-1, 2).double()
        pts.append(p)
        sev.append(torch.full((len(p),), k))
    return torch.cat(pts), torch.cat(sev)


def fcos_hedef(noktalar, seviye, kutular, siniflar, araliklar=FCOS_ARALIK):
    """Vektör sürüm. Dönüş: sınıf (-1 arka plan), atanan gt indeksi, ltrb hedefi, merkezlilik."""
    x, y = noktalar[:, 0:1], noktalar[:, 1:2]                   # [P,1]
    l = x - kutular[None, :, 0]
    t = y - kutular[None, :, 1]
    r = kutular[None, :, 2] - x
    b = kutular[None, :, 3] - y
    ltrb = torch.stack([l, t, r, b], -1)                         # [P,G,4]
    icinde = ltrb.min(-1).values > 0
    m = ltrb.max(-1).values
    lo = torch.tensor([araliklar[k][0] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    hi = torch.tensor([araliklar[k][1] for k in seviye.tolist()], dtype=torch.float64)[:, None]
    gecerli = icinde & (m >= lo) & (m <= hi)
    alan = ((kutular[:, 2] - kutular[:, 0]) * (kutular[:, 3] - kutular[:, 1]))[None].expand_as(m).clone()
    alan[~gecerli] = math.inf
    en_kucuk, gi = alan.min(1)                                   # belirsizlik: en küçük alan
    poz = torch.isfinite(en_kucuk)
    hedef = ltrb[torch.arange(len(noktalar)), gi]
    sinif = torch.where(poz, siniflar[gi], torch.full_like(gi, -1))
    lr_ = hedef[:, [0, 2]]
    tb_ = hedef[:, [1, 3]]
    mz = torch.sqrt((lr_.min(1).values / lr_.max(1).values) * (tb_.min(1).values / tb_.max(1).values))
    mz = torch.where(poz, mz, torch.zeros_like(mz))
    return sinif, torch.where(poz, gi, torch.full_like(gi, -1)), hedef, mz
