def sayi_havuzu(metin):
    return sayilar_kesir(metin.replace("{,}", ","))


def dayanakli(cevap, havuz):
    """Cevaptaki her sayı havuzda (bağlam, soru, araç sonuçları) var mı?"""
    return all(any(yakin(x, v, 1e-3) for v in havuz) for x in sayilar(temiz(cevap)))


def etiketle(q, dz, ILG, cevap, idler, iz=None):
    """Yanlış cevap için bir hata sınıfı (sırayla): uydurma (yanıtsız), araç, geri getirme, uydurma, akıl yürütme, okuma."""
    adimlar = iz["adimlar"] if iz else []
    if iz is not None and cevap is None:
        return "araç hatası"                              # adım sınırında bitmedi
    if q["tur"] == "yok":
        return "uydurma"
    if iz is not None and any(a["hata"] for a in adimlar):
        return "araç hatası"
    if not all(ILG[o] & set(idler) for o in q["olgular"]):
        return "geri getirme hatası"
    havuz = sayi_havuzu(q["soru"]) + sayi_havuzu(" ".join(dz.parcalar[i]["metin"] for i in idler))
    hesaplar = [a for a in adimlar if a["arac"] == "hesapla"]
    for a in hesaplar:
        havuz += sayilar_kesir(a["girdi"]) + sayilar_kesir(a["gozlem"])
    if (q["tur"] != "hesap" or iz is not None) and not dayanakli(cevap, havuz):
        return "uydurma"                                   # cevaptaki sayı ne bağlamda, ne soruda, ne araç sonucunda
    if q["tur"] == "hesap":
        o = q["olgular"][0]
        okundu = any(olgu_dogru(a["girdi"], o) for a in hesaplar) if iz else olgu_dogru(cevap, o)
        sayi_yok = OLGU[o][1] is None
        return "akıl yürütme hatası" if (okundu or sayi_yok or not hesaplar and iz) else "yanlış okuma"
    return "yanlış okuma"
