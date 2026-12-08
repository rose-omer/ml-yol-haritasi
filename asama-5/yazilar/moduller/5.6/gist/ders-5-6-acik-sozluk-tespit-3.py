def gd_siniflar(ids, n):
    """Belirteç konumlarını sınıfa böl: ayraçlar arasındaki her blok bir sınıf adı."""
    bloklar, cur = [], []
    for i, t in enumerate(ids):
        if t in OZEL:
            if cur:
                bloklar.append(cur)
            cur = []
        else:
            cur.append(i)
    assert len(bloklar) == n, (len(bloklar), n)
    return bloklar
