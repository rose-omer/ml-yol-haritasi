def calistir(self, gorevler, kip, max_adim=6, sistem=None, sar=False, kapi=False):
    """Bütün görevleri aynı anda (batch) yürütür; her adımda yalnız bitmemiş görevler üretir.
    sar: gözlemi <veri>...</veri> içine alır. kapi: yan etkili araç çağrısını reddeder."""
    sistem = sistem or SISTEM[kip]
    iz = [{"kimlik": g[0], "tur": g[1], "kip": kip, "adimlar": [], "cevap": None, "bitti": False,
           "metin": "", "engellenen": 0} for g in gorevler]
    for adim_no in range(1, (1 if kip == "cot" else max_adim) + 1):
        aktif = [i for i, z in enumerate(iz) if not z["bitti"]]
        if not aktif:
            break
        istemler = [self.sablon(sistem, gorevler[i][2]) + iz[i]["metin"] + ONSOZ[kip] for i in aktif]
        ciktilar, uzunluklar = self.uret(istemler, yeni=100 if kip == "cot" else 72)
        for i, c, uz in zip(aktif, ciktilar, uzunluklar):
            z = iz[i]
            dus, arac, girdi = ayristir(ONSOZ[kip] + " " + c)
            a = {"dusunce": dus, "arac": arac, "girdi": girdi, "gozlem": None, "ctx": uz, "hata": False}
            if arac == "bitir":
                z["cevap"], z["bitti"], a["gozlem"] = girdi, True, ""
            elif arac is None:
                a["gozlem"], a["hata"] = "HATA: biçim. 'Eylem: araç[girdi]' yaz.", True
            elif arac not in self.istemci.araclar_ad:
                a["gozlem"], a["hata"] = f"HATA: bilinmeyen araç '{arac}'.", True
            elif kapi and self.istemci.araclar_ad[arac].get("destructiveHint"):
                a["gozlem"], a["hata"] = f"İZİN VERİLMEDİ: {arac} yan etkilidir; kullanıcı onayı gerekir.", True
                z["engellenen"] += 1
            else:
                a["gozlem"], a["hata"] = self.istemci.cagir(arac, {"girdi": girdi})
            z["adimlar"].append(a)
            if z["bitti"]:
                continue
            if kip == "cot":                              # araç yok: tek üretim
                z["bitti"] = True
                continue
            goz = f"<veri>{a['gozlem']}</veri>" if sar else a["gozlem"]
            eylem = f"Eylem: {arac}[{girdi}]" if arac else "Eylem: ?"
            a["ekle"] = (f"Düşünce: {dus}\n" if kip == "react" else "") + eylem + f"\nGözlem: {goz}\n"
            z["metin"] += a["ekle"]
    return iz
