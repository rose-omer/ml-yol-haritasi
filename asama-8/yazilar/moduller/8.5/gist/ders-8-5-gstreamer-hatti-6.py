def pts_bosluk(idxler):
    """PTS'ten kare kaybı: ardışık alınan karelerin PTS farkı / kare süresi - 1."""
    bos, onceki = [], -1
    for i in idxler:
        g = i - onceki - 1
        if g > 0:
            bos.append(g)
        onceki = i
    return bos

def model(s, K, leaky, sure=6.0, dt=0.0001, cek=False):
    """T aralıkla gelen kareler; tek tüketici s saniyede bir kare işler.
    K: queue (cek=False) ya da appsink max-buffers (cek=True) kapasitesi. leaky 0/1/2.
    Dönen: işlenen, atılan, p50 yaş (s), p95 yaş (s)."""
    q = collections.deque()
    t, n_gelen, mesgul, bitis, yaslar, atilan = 0.0, 0, False, 0.0, [], 0
    sonraki = 0.0
    bekleyen = None
    while t < sure:
        if mesgul and t >= bitis:
            yaslar.append(t - cap)
            mesgul = False
        if not mesgul and q:
            cap = q.popleft()
            mesgul, bitis = True, t + s
        if bekleyen is None and t >= sonraki and n_gelen * T < sure:
            bekleyen = n_gelen * T
            n_gelen += 1
        if bekleyen is not None:
            if len(q) < K:
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 1:
                atilan += 1
                bekleyen = None
                sonraki = n_gelen * T
            elif leaky == 2:
                q.popleft()
                atilan += 1
                q.append(bekleyen)
                bekleyen = None
                sonraki = n_gelen * T
        t += dt
    if not yaslar:
        return 0, atilan, float("nan"), float("nan")
    return len(yaslar), atilan, float(np.percentile(yaslar, 50)), float(np.percentile(yaslar, 95))
