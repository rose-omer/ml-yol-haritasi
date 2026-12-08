def goreli_indis(konumlar, bit):
    """Deep Compression göreli indis: fark > 2^bit ise dolgu sıfırı ekle."""
    ust = 2 ** bit
    akis, onceki = [], -1
    for p in konumlar:
        d = p - onceki
        while d > ust:                 # sığmıyor: ust kadar ilerle, dolgu sıfırı yaz
            akis.append((ust, "dolgu"))
            d -= ust
        akis.append((d, "deger"))
        onceki = p
    return akis
