def coz_luma(yol, atla=()):
    c = av.open(str(yol))
    s = c.streams.video[0]
    s.codec_context.thread_count = 1
    tb = float(s.time_base)
    cikti = {}
    for k, pk in enumerate(c.demux(s)):
        if k in atla:
            continue
        for fr in pk.decode():
            cikti[int(round(fr.pts * tb * FPS))] = luma_yari(fr)
    c.close()
    return cikti


def kayip_say(temiz, bozuk, esik=35.0):
    """Kayıp paketten sonra gelen kareleri temiz kodla karşılaştırır: eksik kare, PSNR < eşik kare."""
    eksik = [i for i in temiz if i not in bozuk]
    kotu = [i for i in sorted(bozuk) if psnr(temiz[i], bozuk[i]) < esik]
    return eksik, kotu


def bolum4():
    print("=== 4. Paket kaybı: kayıp paket ve anahtar kareyle toparlanma ===")
    sonuclar = {}
    yol0 = TMP / "h264_b0_g30.mp4"
    temiz0 = coz_luma(yol0)
    # 40. paket P karesi (GOP 30-59), 60. paket I karesi
    for ad, yol, temiz, at in [("g30,  P kaybı (paket 40)", yol0, temiz0, 40),
                               ("g30,  I kaybı (paket 60)", yol0, temiz0, 60),
                               ("g120, P kaybı (paket 40)", TMP / "h264_b0_g120.mp4", None, 40)]:
        if temiz is None:
            temiz = coz_luma(yol)
        bozuk = coz_luma(yol, atla={at})
        eksik, kotu = kayip_say(temiz, bozuk)
        sonuclar[ad] = (temiz, bozuk, at)
        ilk, son = (kotu[0], kotu[-1]) if kotu else (-1, -1)
        print(f"{ad}: eksik kare {len(eksik)}, PSNR<35 dB kare {len(kotu)} (kare {ilk}..{son})")
    temiz, bozuk, at = sonuclar["g30,  P kaybı (paket 40)"]
    print("PSNR (dB), g30 P kaybı: " + " ".join(
        f"{i}:{psnr(temiz[i], bozuk[i]):.1f}" for i in (38, 39, 41, 42, 45, 50, 58, 59, 60, 61)))
    # B kaybı: B=2 videoda B türü bir paketi at
    yol2 = TMP / "h264_b2_g30.mp4"
    tur = tur_listesi(yol2)
    temiz2 = coz_luma(yol2)
    c = av.open(str(yol2))
    s = c.streams.video[0]
    tb = float(s.time_base)
    pk_b = None
    for k, pk in enumerate(c.demux(s)):
        if pk.size and k > 40 and tur.get(int(round(pk.pts * tb * FPS))) == "B":
            pk_b = k
            break
    c.close()
    bozuk2 = coz_luma(yol2, atla={pk_b})
    eksik2, kotu2 = kayip_say(temiz2, bozuk2)
    print(f"g30, B=2, B kaybı (paket {pk_b}): eksik kare {len(eksik2)}, PSNR<35 dB kare {len(kotu2)}")
    return sonuclar
