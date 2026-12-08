def uret_onbelleksiz(model, idx, n):
    """Her adımda bütün önek yeniden hesaplanır (Ders 0008, 0012)."""
    for _ in range(n):
        idx = torch.cat([idx, model(idx)[:, -1].argmax(-1, keepdim=True)], 1)
    return idx

def uret_onbellekli(model, idx, n, genislet="sdpa", **kw):
    """Ön doldurma: bütün istem tek ileri geçişte. Kod çözme: her adımda tek token, K ve V önbellekten."""
    onb = onbellek_kur(model, idx.size(0), idx.size(1) + n, **kw)
    logit = model(idx, onb=onb, genislet=genislet)[:, -1]
    for adim in range(n):
        sonraki = logit.argmax(-1, keepdim=True)
        idx = torch.cat([idx, sonraki], 1)
        if adim < n - 1:
            logit = model(sonraki, onb=onb, genislet=genislet)[:, -1]
    return idx, onb
