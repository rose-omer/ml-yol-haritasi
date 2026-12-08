def bolum2():
    print("=== 2. Kare türleri, DTS/PTS ve kod çözücü gecikmesi (tek iş parçacığı) ===")
    for ad in ("h264_b0_g30", "h264_b2_g30"):
        c = av.open(str(TMP / f"{ad}.mp4"))
        s = c.streams.video[0]
        s.codec_context.thread_count = 1
        tb = float(s.time_base)
        paketler, kareler, ilk_cikis = [], [], None
        n_paket = 0
        for pk in c.demux(s):
            if pk.size:
                n_paket += 1
                paketler.append((pk.dts * tb * FPS, pk.pts * tb * FPS, pk.size, pk.is_keyframe))
            for fr in pk.decode():
                if ilk_cikis is None:
                    ilk_cikis = n_paket
                kareler.append((fr.pts * tb * FPS, TUR[int(fr.pict_type)], pk.pts))
        c.close()
        tur = {}
        pts_boyut = {round(p[1]): p[2] for p in paketler}
        for pi, t, _ in kareler:
            tur.setdefault(t, []).append(pts_boyut[round(pi)])
        print(f"-- {ad}: ilk kare {ilk_cikis}. paketten sonra çıktı; "
              f"ilk paketin pts-dts farkı {paketler[0][1] - paketler[0][0]:.1f} kare")
        print("   sıra  dts  pts  bayt  anahtar   (paket = kod çözme sırası)")
        for k, (d, p, b, an) in enumerate(paketler[:8]):
            print(f"   {k:4d} {d:4.0f} {p:4.0f} {b:6d}  {'I' if an else '-'}")
        print("   gösterim sırası, ilk 8 kare: " +
              " ".join(f"{round(pi)}{t}" for pi, t, _ in sorted(kareler[:8])))
        for t in sorted(tur):
            print(f"   {t}: {len(tur[t]):3d} kare, ortalama {st.mean(tur[t]) / 1024:7.1f} KB")


def paket_boyutlari(yol):
    c = av.open(str(yol))
    s = c.streams.video[0]
    I, P = [], []
    for pk in c.demux(s):
        if pk.size:
            (I if pk.is_keyframe else P).append(pk.size)
    c.close()
    return I, P


def bolum2b():
    print("=== 2b. GOP uzunluğu: bit hızı modeli ve RTP paket kaybı modeli (B kare yok) ===")
    I, P = paket_boyutlari(TMP / "h264_b0_g30.mp4")
    si, sp = st.mean(I), st.mean(P)
    print(f"g30: {len(I)} I kare ortalama {si / 1024:.1f} KB, {len(P)} P kare ortalama {sp / 1024:.1f} KB, oran {si / sp:.1f}")
    for g, ad in ((30, "h264_b0_g30"), (120, "h264_b0_g120")):
        tahmin = (si + (g - 1) * sp) / g * FPS * 8 / 1e6
        olculen = (TMP / f"{ad}.mp4").stat().st_size * 8 / (N_KARE / FPS) / 1e6
        print(f"G={g:3d}: model (S_I+(G-1)S_P)/G*fps = {tahmin:.2f} Mb/s, ölçülen {olculen:.2f} Mb/s")
    for mbps in (10, 100):
        print(f"I karenin iletim süresi {mbps} Mb/s bağlantıda: {si * 8 / (mbps * 1e6) * 1000:.1f} ms "
              f"(P kare: {sp * 8 / (mbps * 1e6) * 1000:.2f} ms)")
    ni, np_ = -(-int(si) // 1400), -(-int(sp) // 1400)
    print(f"RTP paketi 1400 bayt: I kare {ni} paket, P kare {np_} paket")
    print(f"{'G':>4s} {'kayıp oranı':>12s} {'bozuk kare %':>13s}")
    for g in (30, 120):
        for rho in (0.001, 0.01):
            temiz = [(1 - rho) ** (ni + j * np_) for j in range(g)]
            print(f"{g:4d} {rho:12.3f} {100 * (1 - np.mean(temiz)):13.1f}")
