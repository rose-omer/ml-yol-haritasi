def kmeans_1b(w, k, iterasyon=30):
    """1 boyutlu k-means, doğrusal ilklendirme (Deep Compression §3.2)."""
    c = torch.linspace(w.min().item(), w.max().item(), k, device=w.device, dtype=w.dtype)
    for _ in range(iterasyon):
        idx = (w[:, None] - c[None, :]).abs().argmin(1)
        top = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, w)
        say = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, torch.ones_like(w))
        c = torch.where(say > 0, top / say.clamp(min=1), c)     # boş küme merkezini koru
    idx = (w[:, None] - c[None, :]).abs().argmin(1)
    return c, idx
