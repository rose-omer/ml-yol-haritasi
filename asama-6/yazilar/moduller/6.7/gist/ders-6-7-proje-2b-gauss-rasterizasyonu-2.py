def birlestir(alfa, renk, bg=0.0):
    """alfa (N,P) önden arkaya sıralı; renk (N,3). Ĉ = Σ T_i α_i c_i + T_N+1 bg  (makale (3)).
    T_i = Π_{j<i}(1-α_j) = exp(Σ_{j<i} log(1-α_j)); α <= 0,99 olduğundan log sonlu."""
    alfa = alfa.clamp(max=ALFA_USTU)
    alfa = alfa * (alfa >= ALFA_ESIK)
    ls = torch.log1p(-alfa)
    T = torch.exp(torch.cumsum(ls, 0) - ls)              # dışlayıcı kümülatif toplam
    w = T * alfa
    Tson = torch.exp(ls.sum(0))
    return w.T @ renk + Tson[:, None] * bg, Tson, T, w
