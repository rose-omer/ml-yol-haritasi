def sec_strateji(ad, Wb, etiketli, b, rng_t):
    n = len(Fhav)
    maske = np.ones(n, bool); maske[etiketli] = False
    aday = np.where(maske)[0]
    if ad == "rastgele":
        return rng_t.choice(aday, b, replace=False)
    p = olasilik(Fhav[aday], Wb).cpu().numpy().astype(np.float64)
    if ad == "k-merkez":
        yeni, _ = k_merkez(Fhav, b, etiketli=etiketli)
        return yeni
    if ad == "en düşük güven":
        sk = en_dusuk_guven(p)
    elif ad == "marj":
        sk = -marj(p)
    elif ad == "entropi":
        sk = entropi(p)
    elif ad == "marj + k-merkez":
        sk = -marj(p)
        on = aday[np.argsort(-sk)[:3 * b]]            # en belirsiz 3b aday
        Xon = Fhav[torch.as_tensor(on, device=cihaz)]
        # çeşitlilik: seçili küme = etiketli + yeni; aday uzayında k-merkez
        mind = torch.cdist(Xon, Fhav[torch.as_tensor(etiketli, device=cihaz)]).min(1).values
        yeni = []
        for _ in range(b):
            j = int(mind.argmax()); yeni.append(on[j])
            mind = torch.minimum(mind, torch.cdist(Xon, Xon[j:j + 1])[:, 0]); mind[j] = -1
        return np.array(yeni)
    return aday[np.argsort(-sk)[:b]]


def dongu(strateji, tohum_, boyutlar, ilk_n):
    r = np.random.default_rng(1000 + tohum_)
    etiketli = r.choice(len(Fhav), ilk_n, replace=False)
    acc = {}
    Wb = egit_bas(Fhav[torch.as_tensor(etiketli, device=cihaz)], Yhav_t[torch.as_tensor(etiketli, device=cihaz)])
    if ilk_n in boyutlar:
        acc[ilk_n] = dogruluk(Wb)
    for hedef in [x for x in boyutlar if x > ilk_n]:
        yeni = sec_strateji(strateji, Wb, etiketli, hedef - len(etiketli), r)
        assert len(set(yeni.tolist()) & set(etiketli.tolist())) == 0 and len(set(yeni.tolist())) == len(yeni)
        etiketli = np.concatenate([etiketli, yeni])
        ix = torch.as_tensor(etiketli, device=cihaz)
        Wb = egit_bas(Fhav[ix], Yhav_t[ix])
        acc[hedef] = dogruluk(Wb)
    return acc


t = time.time()
