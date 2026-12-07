def acgozlu_cekirdek(M, l, proj=128, seed=0):
    """Algoritma 1: açgözlü minimaks çekirdek küme (Denk. 5'in açgözlü yaklaşıklığı), rastgele izdüşümlü.
    M (n,D) GPU. proj=None: izdüşümsüz. Dönüş: seçilen indeksler (l,)"""
    g = torch.Generator().manual_seed(seed)
    if proj is not None and proj < M.shape[1]:
        P = (torch.randn(M.shape[1], proj, generator=g) / math.sqrt(proj)).to(M.device)
        Z = M @ P
    else:
        Z = M
    n = len(Z)
    ilk = int(torch.randint(n, (1,), generator=g))
    sec = torch.empty(l, dtype=torch.long, device=M.device)
    sec[0] = ilk
    z2 = (Z ** 2).sum(1)
    mind = (z2 - 2 * Z @ Z[ilk] + z2[ilk]).clamp_min_(0)
    for i in range(1, l):
        j = torch.argmax(mind)
        sec[i] = j
        mind = torch.minimum(mind, (z2 - 2 * Z @ Z[j] + z2[j]).clamp_min_(0))
    return sec

def kapsama_yaricapi(M, S, chunk=8192):
    """Denk. 5 hedefi: max_{m in M} min_{n in S} ||m-n||_2 (tam uzayda)."""
    r = 0.0
    for s in range(0, len(M), chunk):
        r = max(r, float(torch.cdist(M[s:s + chunk], S).min(1).values.max()))
    return r
