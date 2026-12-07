def en_yakin_komsu(Q, M, chunk=1024):
    """Q (n,D), M (m,D) -> en yakın uzaklık (n,), indeks (n,)"""
    ds, ix = [], []
    for s in range(0, len(Q), chunk):
        d = torch.cdist(Q[s:s + chunk], M)
        v, i = d.min(1)
        ds.append(v); ix.append(i)
    return torch.cat(ds), torch.cat(ix)

def goruntu_skoru(Q, s_yama, ix, M, b=9, yeniden=True):
    """Q (N,hw,D) test yamaları, s_yama (N,hw) en yakın komşu uzaklığı, ix (N,hw) en yakın bankadaki indeks.
    Denk. 6: s* = max yama uzaklığı. Denk. 7: ağırlık w = 1 - exp(s*) / sum_{m in Nb(m*)} exp(||m_test* - m||)."""
    N = Q.shape[0]
    smax, jmax = s_yama.max(1)
    if not yeniden:
        return smax
    out = torch.empty(N, device=Q.device)
    for n in range(N):
        mt = Q[n, jmax[n]]
        mstar = M[ix[n, jmax[n]]]
        nb = torch.cdist(mstar[None], M)[0].topk(b, largest=False).indices        # m*'ın kendisi dahil b en yakın
        dj = torch.cdist(mt[None], M[nb])[0].double()
        w = 1.0 - 1.0 / torch.exp(dj - smax[n].double()).sum()                    # exp(s*)/sum exp(d_j), kararlı biçim
        out[n] = (w * smax[n].double()).float()
    return out
