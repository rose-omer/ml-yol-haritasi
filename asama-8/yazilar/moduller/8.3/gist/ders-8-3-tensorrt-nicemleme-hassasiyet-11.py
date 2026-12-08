    baslik(2, "Motorlar: doğruluk, FP32 ile uyum, gecikme, verim, bellek")
    print(f"{'model':13s} {'top1/1000':>9s} {'top1/10':>8s} {'uyum%':>7s} {'FP32+/-':>9s} {'SQNR dB':>8s} "
          f"{'plan MiB':>8s} {'bağlam MiB':>10s} {'b1 ms':>7s} {'b8 ms':>7s} {'b32 ms':>7s} {'img/s b32':>9s}")
    tablo, motorlar = {}, {}
    for ad in MODELLER:
        if not Path(g(ad + ".plan")).exists():
            continue
        mo = Motor(g(ad + ".plan"))
        mo.hazirla(32)
        lg = []
        for i in range(0, len(vx), 32):
            xb = torch.from_numpy(vx[i:i + 32]).cuda().float() / 255
            xb = (xb - ort_) / ss_
            if len(xb) < 32:
                mo.hazirla(len(xb))
            lg.append(mo.cikarim(xb.to(mo.tip_girdi)).cpu())
        lg = torch.cat(lg).numpy()
        dogru_ref = ref_arg == vy
        dogru_m = lg.argmax(1) == vy
        kaybet = int((dogru_ref & ~dogru_m).sum())
        kazan = int((~dogru_ref & dogru_m).sum())
        tablo[ad] = dict(top1=ilk1(lg), top1_10=ilk1_10(lg), uyum=float((lg.argmax(1) == ref_arg).mean() * 100),
                         sqnr=sqnr_db(ref, lg), kaybet=kaybet, kazan=kazan, plan=Path(g(ad + ".plan")).stat().st_size / 2 ** 20,
                         baglam=mo.bellek_mib, etk_bellek=mo.eng.device_memory_size_v2 / 2 ** 20)
        ins = mo.eng.create_engine_inspector()
        ad_l = json.loads(ins.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
        ad_l = [x if isinstance(x, str) else x.get("Name", "") for x in ad_l]
        tablo[ad]["motor_katman"] = len(ad_l)
        tablo[ad]["yeniden_bicim"] = sum("reformat" in x.lower() or "cast" in x.lower() for x in ad_l)
        motorlar[ad] = mo
    # Gecikme: paylaşılan GPU'da gürültü var. Modeller turlara serpiştirilir; model başına 7 turun en küçük medyanı.
    ms = {ad: {b: float("inf") for b in PROFIL} for ad in motorlar}
    for tur in range(7):
        for b in PROFIL:
            for ad, mo in motorlar.items():
                mo.hazirla(b)
                mo.x.normal_()
                ms[ad][b] = min(ms[ad][b], mo._tur(30, 15))
    for ad, t in tablo.items():
        t.update(b1=ms[ad][1], b8=ms[ad][8], b32=ms[ad][32], verim=32 / ms[ad][32] * 1e3)
        print(f"{ad:13s} {t['top1']:9.2f} {t['top1_10']:8.2f} {t['uyum']:7.2f} {'-' + str(t['kaybet']) + '/+' + str(t['kazan']):>9s} "
              f"{t['sqnr']:8.2f} {t['plan']:8.1f} {t['baglam']:10.0f} {t['b1']:7.3f} {t['b8']:7.3f} {t['b32']:7.3f} {t['verim']:9.0f}")
