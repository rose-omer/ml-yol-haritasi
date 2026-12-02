def odak_weiszfeld(p, q, w=None, yineleme=10):
    """f* = argmin_f sum_i w_i ||p_i - f q_i||. p: merkezlenmiş piksel (n,2), q = (x/z, y/z) (n,2).

    Önce L2 kapalı biçim; sonra yeniden ağırlıklı en küçük kareler (Weiszfeld).
    """
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    pq = (p * q).sum(1)
    qq = (q * q).sum(1)
    f = (w @ pq) / (w @ qq)
    gecmis = [f]
    for _ in range(yineleme):
        r = np.linalg.norm(p - f * q, axis=1)
        a = w / np.maximum(r, 1e-8)
        f = (a @ pq) / (a @ qq)
        gecmis.append(f)
    return f, gecmis
