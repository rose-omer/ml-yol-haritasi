def tespit_ve_kamera_hesapla():
    import torch
    from ultralytics import YOLO
    cihaz = 0 if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    yolo = YOLO(str(AGIRLIK))
    havuz = ThreadPoolExecutor(4)
    out = {}
    for s in SEQ:
        T = seq_uzunluk(s)
        genislik = oku(VERI / s / "img1" / "000001.jpg").shape[1]
        olcek = 2 if genislik >= 1280 else 1
        olcek_ecc = 4 if genislik >= 1280 else 1
        hareketli = s in HAREKETLI
        kutular, skorlar = [], []
        A_s, A_e = [I23.copy()], [I23.copy()]
        g_onceki = e_onceki = None
        for b0 in range(1, T + 1, 16):
            ims = list(havuz.map(oku, [VERI / s / "img1" / f"{t:06d}.jpg" for t in range(b0, min(b0 + 16, T + 1))]))
            t0 = time.time()
            res = yolo.predict(ims, imgsz=1280, conf=0.1, classes=[0], verbose=False, device=cihaz)
            if cihaz != "cpu":
                torch.cuda.synchronize()
            sure["yolo"] += time.time() - t0
            for im, r in zip(ims, res):
                bx = r.boxes.xyxy.cpu().numpy().astype(float); cf = r.boxes.conf.cpu().numpy().astype(float)
                t0 = time.perf_counter()
                g = gri_kucuk(im, olcek)
                if g_onceki is not None:
                    A_s.append(kamera_seyrek(g_onceki, g, kutular[-1][cf_onceki >= 0.3] if len(kutular[-1]) else kutular[-1], olcek))
                sure["seyrek"] += time.perf_counter() - t0
                if hareketli:
                    t0 = time.perf_counter()
                    e = gri_kucuk(im, olcek_ecc)
                    if e_onceki is not None:
                        A_e.append(kamera_ecc(e_onceki, e, olcek_ecc))
                    sure["ecc"] += time.perf_counter() - t0
                    sure["kare_ecc"] += 1
                    e_onceki = e
                g_onceki = g; cf_onceki = cf
                kutular.append(bx); skorlar.append(cf)
                sure["kare"] += 1
        out[s + "_kutu"] = nesne_dizisi(kutular)
        out[s + "_skor"] = nesne_dizisi(skorlar)
        out[s + "_A"] = np.array(A_s)
        out[s + "_E"] = np.array(A_e)
    out["sure"] = np.array([sure["yolo"], sure["seyrek"], sure["ecc"], sure["kare"], sure["kare_ecc"]])
    np.savez(onbellek, **out)
    return out
