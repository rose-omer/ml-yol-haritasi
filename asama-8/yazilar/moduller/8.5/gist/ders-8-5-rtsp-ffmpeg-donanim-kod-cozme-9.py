def yolo_modeli():
    from ultralytics import YOLO
    m = YOLO(str(YOLO_PT)).model.cuda().half().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def akis_is(yol, kod, kuyruk, dur, no):
    c = av.open(str(yol))
    s = c.streams.video[0]
    if kod == "cuvid":
        cc = av.codec.CodecContext.create("h264_cuvid", "r")
        cc.extradata = s.codec_context.extradata
    else:
        cc = s.codec_context
        cc.thread_count = 2
    while not dur.is_set():
        c.seek(0)
        for pk in c.demux(s):
            if dur.is_set():
                break
            if pk.size == 0:
                continue
            for fr in cc.decode(pk):
                kuyruk.put((no, time.perf_counter(), fr.to_ndarray(format="nv12")))
    c.close()


def coklu_akis(model, kod, batch, n_akis=4, sure=8.0):
    yol = TMP / "h264_b0_g30.mp4"
    kuyruk = queue.Queue(maxsize=32)
    dur = threading.Event()
    ths = [threading.Thread(target=akis_is, args=(yol, kod, kuyruk, dur, i), daemon=True) for i in range(n_akis)]
    proc = psutil.Process()
    torch.cuda.reset_peak_memory_stats()
    # ısınma (kod çözme iş parçacıkları ısınmadan sonra başlar)
    x = torch.zeros(batch, 3, 640, 640, device="cuda", dtype=torch.half)
    with torch.no_grad():
        for _ in range(5):
            model(x)
    torch.cuda.synchronize()
    for t in ths:
        t.start()
    cpu0, t0 = sum(proc.cpu_times()[:2]), time.perf_counter()
    sayi = [0] * n_akis
    gecikme, kuyruk_en = [], 0
    while time.perf_counter() - t0 < sure:
        parti = []
        try:
            parti.append(kuyruk.get(timeout=1))
        except queue.Empty:
            continue
        while len(parti) < batch:
            try:
                parti.append(kuyruk.get(timeout=0.03))
            except queue.Empty:
                break
        kuyruk_en = max(kuyruk_en, kuyruk.qsize())
        nv = torch.from_numpy(np.stack([p[2] for p in parti])).cuda(non_blocking=True)
        imgs = []
        for k in range(nv.shape[0]):
            rgb = nv12_rgb_gpu(nv[k], H, W) / 255.0
            imgs.append(F.interpolate(rgb[None], size=(640, 640), mode="bilinear", align_corners=False))
        x = torch.cat(imgs).half()
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()
        tt = time.perf_counter()
        for p in parti:
            sayi[p[0]] += 1
            gecikme.append((tt - p[1]) * 1000)
    gecen = time.perf_counter() - t0
    cpu = 100 * (sum(proc.cpu_times()[:2]) - cpu0) / gecen
    dur.set()
    for t in ths:
        t.join(timeout=5)
    while not kuyruk.empty():
        kuyruk.get_nowait()
    toplam = sum(sayi)
    return toplam / gecen, [s / gecen for s in sayi], np.percentile(gecikme, 50), np.percentile(gecikme, 95), \
        cpu, torch.cuda.max_memory_allocated() / 2 ** 20, kuyruk_en


def bolum9():
    print("=== 9. Dört akış -> kuyruk -> batch'li YOLO11n (FP16, 640x640, NMS yok) ===")
    print("Akış kaynağı: yerel dosya, kod çözme en hızlı gidişle. Ağırlık: yolo11n.pt. Ön işlem: GPU'da NV12->RGB + yeniden boyutlama.")
    m = yolo_modeli()
    nv = torch.zeros(1620, 1920, dtype=torch.uint8, device="cuda")
    on = cuda_sure(lambda: F.interpolate(nv12_rgb_gpu(nv, H, W)[None] / 255.0, size=(640, 640), mode="bilinear"), n=50)
    for b in (1, 4):
        xb = torch.zeros(b, 3, 640, 640, device="cuda", dtype=torch.half)
        with torch.no_grad():
            ms = cuda_sure(lambda: m(xb), n=50)
        print(f"yalnız model, batch {b}: {ms:.2f} ms ({1000 * b / ms:.0f} kare/s); ön işlem (NV12->RGB + boyutlama) kare başına {on:.2f} ms")
    print(f"{'kod çözme':10s} {'batch':>5s} {'toplam FPS':>11s} {'akış başına FPS':>28s} {'gecikme p50/p95 ms':>20s} "
          f"{'CPU%':>6s} {'tepe GPU MB':>11s} {'kuyruk':>6s}")
    sonuc = {}
    for kod, batch in [("yazılım", 1), ("yazılım", 4), ("cuvid", 1), ("cuvid", 4)]:
        try:
            top, ak, p50, p95, cpu, mb, kq = coklu_akis(m, "cuvid" if kod == "cuvid" else "sw", batch)
        except Exception as e:
            print(f"{kod:10s} {batch:5d} çalışmadı ({type(e).__name__}: {e})")
            continue
        sonuc[(kod, batch)] = top
        print(f"{kod:10s} {batch:5d} {top:11.1f} {' '.join(f'{a:6.1f}' for a in ak):>28s} "
              f"{p50:9.0f}/{p95:<9.0f} {cpu:6.0f} {mb:11.0f} {kq:6d}")
    return sonuc
