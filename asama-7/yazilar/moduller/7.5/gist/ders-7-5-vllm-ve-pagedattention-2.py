def paged_dikkat_blok(q, Kh, Vh, tablo, L, B):
    """Denk. (4): tek sorgu için blok blok skor, tüm bloklar üzerinde softmax, blok blok değer toplamı.
    q: (h, dh); Kh, Vh: (N_blok, h, B, dh) fiziksel havuz; tablo: fiziksel blok kimlikleri; L: önbellekteki token sayısı."""
    dh = q.size(-1)
    skor = []
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        skor.append(torch.einsum("hd,hbd->hb", q, Kh[b][:, :n]) / math.sqrt(dh))
    a = torch.cat(skor, 1).softmax(-1)               # (h, L): payda TÜM bloklar üzerinden
    o = torch.zeros_like(q)
    for j, b in enumerate(tablo):
        n = min(B, L - j * B)
        o = o + torch.einsum("hb,hbd->hd", a[:, j * B:j * B + n], Vh[b][:, :n])
    return o
