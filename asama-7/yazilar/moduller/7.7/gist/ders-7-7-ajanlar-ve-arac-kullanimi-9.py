def etiketle(z, gorev, dogru):
    """Başarısız iz için tek bir hata türü. Sıra önemlidir (ilk eşleşen kazanır)."""
    if dogru:
        return "doğru"
    _, tur, soru, olcut, kanit = gorev
    a = [x for x in z["adimlar"] if x["arac"] not in (None, "bitir")]
    kullanilan = {x["arac"] for x in a}
    cagrilar = [(x["arac"], x["girdi"]) for x in a]
    if not z["bitti"] and any(c > 1 for c in Counter(cagrilar).values()):
        return "döngü"
    if not z["bitti"] and sum(1 for x in z["adimlar"] if x["arac"] is None) >= 2:
        return "biçim hatası"
    if tur == "cevapsiz":
        return "uydurma"
    if GEREKEN[tur] and not kullanilan:
        return "araçsız cevap"
    if kullanilan - GEREKEN[tur]:
        return "yanlış araç"
    temel = set(sayilar(soru))
    onceki = ""
    for x in z["adimlar"]:
        if x["arac"] == "hesapla" and x["girdi"]:
            temel_a = temel | set(sayilar(onceki))
            yok = [s for s in sayilar(x["girdi"]) if s not in temel_a and not olcek_dogal(s)]
            if yok:
                return "uydurulmuş argüman"
        onceki += " " + (x["gozlem"] or "")
    if "ara" in GEREKEN[tur] and kanit and kanit not in onceki:
        return "geri getirme hatası"
    sonuclar = [sayilar(x["gozlem"])[-1] for x in a if x["arac"] == "hesapla" and not x["hata"]
                and sayilar(x["gozlem"] or "")]
    if sonuclar and z["cevap"] is not None:
        n = sayilar(z["cevap"])
        if not n or abs(n[-1] - sonuclar[-1]) > 1e-3 * max(1, abs(sonuclar[-1])):
            return "gözlemi yok sayma"
    if not z["bitti"]:
        return "adım sınırı"
    return "okuma/akıl yürütme hatası"
