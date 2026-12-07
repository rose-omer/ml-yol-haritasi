def grup_dikkat(q, K, V, maske=None, nedensel=False):
    """Gruplanmış dikkat, genişletmeden. q: (B, h, T, dh); K, V: (B, G, Tk, dh). h = G r; baş i, grup i // r'dir.
    Sorguları (B, G, r, T, dh) olarak görür: her grubun K'si r sorgu başı için BİR kez okunur."""
    B, h, T, dh = q.shape
    G, Tk = K.size(1), K.size(2)
    q5 = q.reshape(B, G, h // G, T, dh)
    s = torch.einsum("bgrtd,bgkd->bgrtk", q5, K) / math.sqrt(dh)
    if nedensel:
        maske = torch.ones(T, Tk, dtype=torch.bool, device=q.device).tril()
    if maske is not None:
        s = s.masked_fill(~maske, float("-inf"))
    return torch.einsum("bgrtk,bgkd->bgrtd", s.softmax(-1), V).reshape(B, h, T, dh)
