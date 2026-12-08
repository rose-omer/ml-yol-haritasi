def taban_goruntu():
    rng = np.random.default_rng(23)
    dusuk = rng.integers(0, 256, (36, 64, 3), dtype=np.uint8)
    return cv2.resize(dusuk, (W, H), interpolation=cv2.INTER_CUBIC)


def kare_uret(taban, i):
    """i. kare: taban görüntü kayar, parlaklık gürültüsü ve hareketli kare eklenir."""
    img = np.roll(taban, (2 * i, 4 * i), axis=(0, 1)).astype(np.int16)
    gur = np.random.default_rng(1000 + i).integers(-3, 4, (H, W, 1), dtype=np.int16)
    img = np.clip(img + gur, 0, 255).astype(np.uint8)
    y0, x0 = 100 + (3 * i) % 800, 200 + (5 * i) % 1500
    img[y0:y0 + 120, x0:x0 + 160] = 255
    return img


def video_yaz():
    taban = taban_goruntu()
    kaplar, akimlar, sure = {}, {}, {}
    for ad, (codec, gop, b, crf) in VIDEOLAR.items():
        k = av.open(str(TMP / f"{ad}.mp4"), "w")
        s = k.add_stream(codec, rate=FPS)
        s.width, s.height, s.pix_fmt = W, H, "yuv420p"
        if codec == "libx264":
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}"
            s.options = {"crf": str(crf), "preset": "veryfast", "x264-params": p}
        else:
            p = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes={b}:log-level=error"
            s.options = {"crf": str(crf), "preset": "veryfast", "x265-params": p}
        kaplar[ad], akimlar[ad], sure[ad] = k, s, 0.0
    for i in range(N_KARE):
        fr = av.VideoFrame.from_ndarray(kare_uret(taban, i), format="rgb24")
        fr.pts, fr.time_base = i, Fraction(1, FPS)
        for ad in VIDEOLAR:
            t0 = time.perf_counter()
            for pk in akimlar[ad].encode(fr):
                kaplar[ad].mux(pk)
            sure[ad] += time.perf_counter() - t0
    for ad in VIDEOLAR:
        t0 = time.perf_counter()
        for pk in akimlar[ad].encode():
            kaplar[ad].mux(pk)
        sure[ad] += time.perf_counter() - t0
        kaplar[ad].close()
    return taban, sure


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def luma_yari_tam(fr):
    return fr.to_ndarray(format="gray")


def bolum1(taban, sure):
    print("=== 1. Sentetik 1080p video, 240 kare, 30 FPS ===")
    print(f"{'video':14s} {'boyut_KB':>9s} {'Mb/s':>6s} {'KB/kare':>8s} {'kodlama_ms/kare':>16s} {'PSNR_dB':>8s}")
    ornek = list(range(5, N_KARE, 24))
    orijinal = {i: cv2.cvtColor(kare_uret(taban, i), cv2.COLOR_RGB2GRAY) for i in ornek}
    for ad in VIDEOLAR:
        yol = TMP / f"{ad}.mp4"
        kb = yol.stat().st_size / 1024
        mbps = yol.stat().st_size * 8 / (N_KARE / FPS) / 1e6
        c = av.open(str(yol))
        ps = []
        for fr in c.decode(video=0):
            i = int(round(fr.pts * fr.time_base * FPS))
            if i in orijinal:
                ps.append(psnr(luma_yari_tam(fr), orijinal[i]))
        c.close()
        print(f"{ad:14s} {kb:9.0f} {mbps:6.2f} {kb / N_KARE:8.1f} {1000 * sure[ad] / N_KARE:16.1f} {st.mean(ps):8.2f}")
    print("PSNR: 10 örnek karede, tam çözünürlükte parlaklık (Y) düzleminde, özgün kareye göre.")
