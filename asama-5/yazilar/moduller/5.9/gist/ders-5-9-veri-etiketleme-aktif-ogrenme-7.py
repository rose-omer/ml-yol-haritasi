def k_merkez(X, k, etiketli=None, ilk=0):
    """Açgözlü k-merkez: X (n,d) torch. etiketli: zaten seçili indeksler (dizi). Dönüş: yeni indeksler, yarıçap geçmişi.
    min_d[i] = i'nin seçili kümeye uzaklığı; her adımda en büyük min_d'li nokta seçilir."""
    n = len(X)
    mind = torch.full((n,), float("inf"), device=X.device)
    yeni, yar = [], []
    if etiketli is not None and len(etiketli):
        for s in range(0, len(etiketli), 1024):
            mind = torch.minimum(mind, torch.cdist(X, X[torch.as_tensor(etiketli[s:s + 1024], device=X.device)]).min(1).values)
    else:
        yeni.append(ilk); mind = torch.cdist(X, X[ilk:ilk + 1])[:, 0]; yar.append(float(mind.max())); k -= 1
    for _ in range(k):
        j = int(mind.argmax())
        yeni.append(j)
        mind = torch.minimum(mind, torch.cdist(X, X[j:j + 1])[:, 0])
        yar.append(float(mind.max()))
    return np.array(yeni), yar


def yaricap(X, secili):
    return float(torch.cdist(X, X[torch.as_tensor(secili, device=X.device)]).min(1).values.max())
