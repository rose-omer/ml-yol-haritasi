def launch_baglama(aciklama):
    """gst-launch tarzı dizgiyi böler, ardışık öğeleri yetenek kesişimiyle bağlar. (parse_launch modeli)"""
    parcalar = [p.strip() for p in aciklama.split("!")]
    onceki, onceki_ad, filtre, sonuc = None, None, None, []
    for p in parcalar:
        ilk = p.split()[0]
        if "/" in ilk.split(",")[0]:
            media, *alanlar = ilk.split(",")
            d = {a.split("=")[0]: a.split("=")[1] for a in alanlar}
            filtre = Caps(media, **d)
            continue
        if ilk not in KAYIT:
            return sonuc + [f"HATA: no element \"{ilk}\""]
        sink, src, _ = KAYIT[ilk]
        if onceki is not None:
            if sink is None:
                return sonuc + [f"HATA: {ilk} kaynak öğedir, girişi yok"]
            hat = onceki
            if filtre is not None:
                hat = hat.kesisim(filtre) if hat else None
            k = hat.kesisim(sink) if hat else None
            if k is None:
                sol = f"[{onceki}] ∩ filtre [{filtre}]" if filtre is not None and onceki.kesisim(filtre) is None                     else f"[{hat}] ∩ [{sink}]"
                return sonuc + [f"HATA: {onceki_ad} -> {ilk}: not-negotiated: {sol} = boş"]
            sonuc.append(f"{onceki_ad} -> {ilk}: {k}")
        onceki, onceki_ad, filtre = src, ilk, None
    return sonuc
