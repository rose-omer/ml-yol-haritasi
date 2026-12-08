def birlestir(inst, stuff_harita, H, W, skor_esik=0.5, kalan_esik=0.5, sira="skor"):
    """Panoptik birleştirme. inst: [{'kat','skor','maske'(bool HxW)}]; stuff_harita: (H,W) doku sınıfı (0 = yok).
    Örnekler skora göre azalan (ya da sira='skor_artan' / 'alan') boyanır; önceden boyanan pikseller korunur;
    kalan alan / özgün alan < kalan_esik ise örnek atılır. Boşta kalanlara doku sınıfı yazılır."""
    pan = np.zeros((H, W), np.int32)
    kat = {}
    adaylar = [d for d in inst if d["skor"] >= skor_esik]
    if sira == "skor":
        adaylar.sort(key=lambda d: -d["skor"])
    elif sira == "skor_artan":
        adaylar.sort(key=lambda d: d["skor"])
    elif sira == "alan":
        adaylar.sort(key=lambda d: -int(d["maske"].sum()))
    nid = 1
    for d in adaylar:
        ozgun = int(d["maske"].sum())
        if ozgun == 0:
            continue
        yeni = d["maske"] & (pan == 0)
        if yeni.sum() / ozgun < kalan_esik or yeni.sum() == 0:
            continue
        pan[yeni] = nid
        kat[nid] = d["kat"]
        nid += 1
    for s in np.unique(stuff_harita):
        if s == 0:
            continue
        yer = (stuff_harita == s) & (pan == 0)
        if yer.any():
            pan[yer] = 500 + int(s)
            kat[500 + int(s)] = int(s)
    return pan, kat
