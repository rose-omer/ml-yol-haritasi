def temiz(c):
    """Kaynak göstergelerini [n] ve numaralama işaretlerini (1) kaldırır; sayı ayıklamayı bozmasınlar."""
    c = re.sub(r"\[\d+\]", " ", c)
    return re.sub(r"\(\d\)", " ", c)


def sayilar_kesir(c):
    """Metindeki sayılar ve a/b kesirleri."""
    x = sayilar(c)
    for a, b in re.findall(r"(\d+(?:[.,]\d+)?)\s*/\s*(\d+(?:[.,]\d+)?)", c):
        a, b = float(a.replace(",", ".")), float(b.replace(",", "."))
        if b:
            x.append(a / b)
    return x


def yakin(x, v, goreli=2e-3):
    return abs(x - v) <= max(goreli * abs(v), 1e-9)


def olgu_dogru(c, o):
    sayi = OLGU[o][1]
    if sayi is None:
        return r25.dogru_mu(c, SORULAR[o][3])
    if any(yakin(x, v) for x in sayilar_kesir(c) for v in sayi):
        return True
    return any(norm_cevap(a) in norm_cevap(c) for a in ALT.get(o, []))


def dogru_mu(q, cevap):
    if cevap is None:
        return False
    c = temiz(cevap)
    bilmiyor = "bilmiyorum" in norm_cevap(c)
    if q["tur"] == "yok":
        return bilmiyor
    if bilmiyor:
        return False
    if q["tur"] == "hesap":
        n = sayilar(c)
        return bool(n) and yakin(n[-1], q["gold"])
    return all(olgu_dogru(c, o) for o in q["olgular"])
